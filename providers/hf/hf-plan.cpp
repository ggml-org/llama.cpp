#include "hf-plan.h"

#include "common.h"
#include "download-internal.h"
#include "hf-cache.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace {

common_model_file to_model_file(const hf_cache::hf_file & f) {
    common_model_file file;
    file.path       = f.path;
    file.url        = f.url;
    file.local_path = f.local_path;
    file.final_path = f.final_path;
    return file;
}

// Q4_0 -> 4, F16 -> 16, NVFP4 -> 4, Q8_K_M -> 8, etc
int extract_quant_bits(const std::string & filename) {
    auto split = get_gguf_split_info(filename);

    auto pos = split.tag.find_first_of("0123456789");
    if (pos == std::string::npos) {
        return 0;
    }

    return std::stoi(split.tag.substr(pos));
}

hf_cache::hf_files get_split_files(const hf_cache::hf_files & files,
                                   const hf_cache::hf_file  & file) {
    auto split = get_gguf_split_info(file.path);

    if (split.count <= 1) {
        return {file};
    }
    hf_cache::hf_files result;

    for (const auto & f : files) {
        auto split_f = get_gguf_split_info(f.path);
        if (split_f.count == split.count && split_f.prefix == split.prefix) {
            result.push_back(f);
        }
    }
    return result;
}

// pick the best sibling GGUF whose filename contains `keyword` (e.g. "mmproj" / "mtp"),
// preferring deeper shared directory prefix with the model, then exact `tag` match,
// then closest quantization to the tag when given, or to the model otherwise
hf_cache::hf_file find_best_sibling(const hf_cache::hf_files & files,
                                    const std::string        & model,
                                    const std::string        & keyword,
                                    const std::string        & tag = "") {
    hf_cache::hf_file best;
    size_t best_depth = 0;
    int best_diff = 0;
    bool best_exact = false;
    bool found = false;

    std::string tag_upper = tag;
    for (char & c : tag_upper) {
        c = (char) std::toupper((unsigned char) c);
    }

    int model_bits = 0;
    if (!tag_upper.empty()) {
        auto pos = tag_upper.find_first_of("0123456789");
        model_bits = pos == std::string::npos ? 0 : std::stoi(tag_upper.substr(pos));
    } else {
        model_bits = extract_quant_bits(model);
    }
    auto model_parts = string_split<std::string>(model, '/');
    auto model_dir = model_parts.end() - 1;

    for (const auto & f : files) {
        if (!string_ends_with(f.path, ".gguf") ||
            f.path.find(keyword) == std::string::npos) {
            continue;
        }

        auto sib_parts = string_split<std::string>(f.path, '/');
        auto sib_dir = sib_parts.end() - 1;

        auto [_, dir] = std::mismatch(model_parts.begin(), model_dir,
                                      sib_parts.begin(), sib_dir);
        if (dir != sib_dir) {
            continue;
        }

        size_t depth = dir - sib_parts.begin();
        auto bits = extract_quant_bits(f.path);
        auto diff = std::abs(bits - model_bits);

        std::string path_upper = f.path;
        for (char & c : path_upper) {
            c = (char) std::toupper((unsigned char) c);
        }
        bool exact = !tag_upper.empty() && path_upper.find("-" + tag_upper + ".") != std::string::npos;

        if (!found || depth > best_depth ||
            (depth == best_depth && exact && !best_exact) ||
            (depth == best_depth && exact == best_exact && diff < best_diff)) {
            best = f;
            best_depth = depth;
            best_diff = diff;
            best_exact = exact;
            found = true;
        }
    }
    return best;
}

void list_available_gguf_files(const hf_cache::hf_files & files) {
    LOG_INF("Available GGUF files:\n");
    for (const auto & f : files) {
        if (string_ends_with(f.path, ".gguf")) {
            LOG_INF(" - %s\n", f.path.c_str());
        }
    }
}

} // namespace

namespace hf_plan {

namespace {

const hf_cache::hf_file * find_context_file(const hf_plan_context & context, const common_model_file & file) {
    for (const auto & hf : context.files) {
        if (hf.path == file.path) {
            return &hf;
        }
    }
    return nullptr;
}

} // namespace

hf_plan_result get_plan(
                       const common_params_model & model,
                       const common_download_opts & opts) {
    hf_plan_result result;
    common_model_plan & plan = result.plan;
    hf_cache::hf_files all;

    auto [repo, tag] = common_download_split_repo_tag(model.hf_repo);

    if (!opts.offline) {
        all = hf_cache::get_repo_files(repo, opts.bearer_token);
    }
    if (all.empty()) {
        all = hf_cache::get_cached_files(repo);
    }
    if (all.empty()) {
        return result;
    }

    result.context.files = all;

    // if preset.ini exists in the repo root, download only that file
    for (const auto & f : all) {
        if (f.path == "preset.ini") {
            plan.preset = to_model_file(f);
            return result;
        }
    }

    hf_cache::hf_file primary;

    const auto & sidecars = common_download_sidecars();

    if (!model.hf_file.empty()) {
        for (const auto & f : all) {
            if (f.path == model.hf_file) {
                primary = f;
                break;
            }
        }
        if (primary.path.empty()) {
            // keep the legacy entry point name, so the user-visible log text is unchanged;
            // renaming it is a deliberate behavior change for a later step
            LOG_ERR("%s: file '%s' not found in repository\n",
                    "common_download_get_hf_plan", model.hf_file.c_str());
            list_available_gguf_files(all);
            return result;
        }
    } else {
        primary = find_best_model(all, tag);
        // a requested draft can resolve on its own, without a full model of the same tag
        const bool want_draft = std::any_of(sidecars.begin(),
                                            sidecars.end(),
                                            [&](const common_download_sidecar & s) {
            return s.draft && opts.*s.opt;
        });
        if (primary.path.empty() && !want_draft) {
            // keep the legacy entry point name, so the user-visible log text is unchanged;
            // renaming it is a deliberate behavior change for a later step
            LOG_ERR("%s: no GGUF files found in repository %s\n",
                    "common_download_get_hf_plan", repo.c_str());
            list_available_gguf_files(all);
            return result;
        }
    }

    if (!primary.path.empty()) {
        plan.primary = to_model_file(primary);
        for (const auto & f : get_split_files(all, primary)) {
            plan.model_files.push_back(to_model_file(f));
        }
    }

    // a draft resolves at the tag, the mmproj pairs with the model
    for (const auto & s : sidecars) {
        if (!(opts.*s.opt)) {
            continue;
        }
        if (s.draft) {
            plan.*s.file = to_model_file(find_best_sibling(all, primary.path, s.keyword, tag));
        } else if (!primary.path.empty()) {
            plan.*s.file = to_model_file(find_best_sibling(all, primary.path, s.keyword));
        }
    }

    const bool has_draft = std::any_of(sidecars.begin(),
                                       sidecars.end(),
                                       [&](const common_download_sidecar & s) {
        return s.draft && !(plan.*s.file).local_path.empty();
    });
    if (primary.path.empty() && !has_draft) {
        // keep the legacy entry point name, so the user-visible log text is unchanged;
        // renaming it is a deliberate behavior change for a later step
        LOG_ERR("%s: no GGUF files found in repository %s\n",
                "common_download_get_hf_plan", repo.c_str());
        list_available_gguf_files(all);
    }

    return result;
}

common_download_task make_task(
                              const hf_plan_context & context,
                              const common_model_file & file,
                              const common_download_opts & opts,
                              std::function<void()> on_done) {
    common_download_task task;
    task.opts       = opts;
    task.on_done    = std::move(on_done);
    task.skip_etag  = true;
    if (const auto * hf = find_context_file(context, file)) {
        task.url        = hf->url;
        task.local_path = hf->local_path;
        task.lock_path  = hf_cache::get_lock_path(hf->repo_id, hf->oid);
        task.alt_path   = hf->final_path;
    } else {
        throw std::runtime_error("file not found in HF plan context: " + file.path);
    }
    return task;
}

std::string finalize(
                   const hf_plan_context & context,
                   const common_model_file & file,
                   const std::function<bool()> & keep_waiting) {
    if (const auto * hf = find_context_file(context, file)) {
        return hf_cache::finalize_file(*hf, keep_waiting);
    }
    throw std::runtime_error("file not found in HF plan context: " + file.path);
}

} // namespace hf_plan
