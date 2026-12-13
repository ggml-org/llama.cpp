#include "server-slot-sched.h"

#include "common.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <new>
#include <optional>
#include <regex>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

static constexpr uint64_t MAX_ADDRESSABLE_SIZE = std::min<uint64_t>(PTRDIFF_MAX, std::min<uint64_t>(SIZE_MAX, (uint64_t) std::numeric_limits<std::streamsize>::max()));
// efficiency: 1 GiB cap when available memory is unknown; replace with platform memory queries if larger multimodal prompts need it
static constexpr uint64_t MAX_TOKENS_BYTES_UNKNOWN_MEM = std::min<uint64_t>(1024ull * 1024ull * 1024ull, MAX_ADDRESSABLE_SIZE / 3);

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

// TODO: the lock is held for a whole operation, the reads and writes of the large files included
//       this is simple and correct, but the servers that share the directory wait for each other
struct server_cache_disk_lock {
    common_file_lock & lock;

    server_cache_disk_lock(common_file_lock & lock) : lock(lock) {
        static bool warned = false;
        if (!lock.acquire() && !warned) {
            warned = true;
            SRV_WRN("%s", "failed to lock the disk prompt cache directory, do not share it with another server\n");
        }
    }

    ~server_cache_disk_lock() {
        lock.close();
    }
};

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");
static_assert(offsetof(server_cache_disk_header, size_main)        == 32, "unexpected size_main offset");
static_assert(offsetof(server_cache_disk_header, size_checkpoints) == 48, "unexpected size_checkpoints offset");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// memory that can be allocated now, UINT64_MAX when it is not known
static uint64_t available_memory() {
#if defined(__linux__)
    std::ifstream in("/proc/meminfo");

    std::string name;
    uint64_t value = 0;
    while (in >> name) {
        if (name == "MemAvailable:" && in >> value) {
            return value > UINT64_MAX / 1024 ? UINT64_MAX - 1 : value * 1024;
        }
    }
#endif

    return UINT64_MAX;
}

// reads the header and the tokens, the stream is left at the start of the state
// returns nullopt when the tokens do not fit in the memory, the file is kept
static std::optional<server_cache_disk_header> read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, uint64_t size_available, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    if (header.size_tokens % sizeof(llama_token) != 0) {
        throw std::runtime_error("invalid header");
    }

    // the sizes are checked one by one: their sum can wrap
    uint64_t size_rest = entry.size;
    for (const uint64_t size : { uint64_t(sizeof(header)), header.size_tokens, header.size_main, header.size_drft, header.size_checkpoints }) {
        if (size > size_rest) {
            throw std::runtime_error("invalid header");
        }
        size_rest -= size;
    }

    if (size_rest != 0) {
        throw std::runtime_error("invalid header");
    }

    // deserialize() keeps packed tokens, decoded tokens and the result alive together (~3x peak)
    const uint64_t size_tokens_peak = header.size_tokens > UINT64_MAX / 3 ? UINT64_MAX : header.size_tokens * 3;
    if (!server_prompt_cache_disk_fits_memory(size_tokens_peak, size_available) ||
            (size_available == UINT64_MAX && header.size_tokens > MAX_TOKENS_BYTES_UNKNOWN_MEM)) {
        if (size_available == UINT64_MAX) {
            SRV_WRN(" - prompt tokens size %.3f MiB exceeds %.3f MiB limit, not loading '%s'\n",
                    header.size_tokens / (1024.0 * 1024.0), MAX_TOKENS_BYTES_UNKNOWN_MEM / (1024.0 * 1024.0), entry.name.c_str());
        } else if (size_tokens_peak > MAX_ADDRESSABLE_SIZE) {
            SRV_WRN(" - prompt tokens peak size %.3f MiB (%.3f MiB on disk) exceeds %.3f MiB addressable memory, not loading '%s'\n",
                    size_tokens_peak / (1024.0 * 1024.0), header.size_tokens / (1024.0 * 1024.0), (double) MAX_ADDRESSABLE_SIZE / (1024.0 * 1024.0), entry.name.c_str());
        } else {
            SRV_WRN(" - prompt tokens peak size %.3f MiB (%.3f MiB on disk) does not fit in the %.3f MiB of available memory, not loading '%s'\n",
                    size_tokens_peak / (1024.0 * 1024.0), header.size_tokens / (1024.0 * 1024.0), size_available / (1024.0 * 1024.0), entry.name.c_str());
        }
        return std::nullopt;
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    if (header.size_tokens > 0) {
        read_bytes(in, tokens_data.data(), header.size_tokens);
    }

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, uint64_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock((this->dir / ".lock").string()) {
    server_cache_disk_lock guard(lock);
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    const std::string limit = limit_size > 0 ? string_format("%.3f MiB", limit_size / (1024.0 * 1024.0)) : "no limit";

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu files of other models, %.3f MiB (limit: %s)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit.c_str());
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    bool     have_mem       = false;
    uint64_t size_available = UINT64_MAX;

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = file.file_size(ec);
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end()) {
                // the header of a known file is not read again
                entry.tokens = std::move(it->tokens);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    if (!in.is_open()) {
                        // a file that cannot be opened now can still be a valid file
                        SRV_WRN("cannot open '%s'\n", name.c_str());
                        continue;
                    }
                    if (!have_mem) {
                        size_available = available_memory();
                        have_mem = true;
                    }
                    const auto header_opt = read_header(in, compat, has_mtmd, size_available, entry);
                    if (!header_opt) {
                        // keep the file on disk and omit from entries so a later refresh() retries when memory frees up
                        continue;
                    }
                    if (size_available != UINT64_MAX) {
                        size_available = header_opt->size_tokens < size_available ? size_available - header_opt->size_tokens : 0;
                    }
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    continue;
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
}

uint64_t server_prompt_cache_disk::size() const {
    uint64_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// the tokens of a prompt in the form that is written to a file, empty if they cannot be serialized
static std::vector<char> serialize_tokens(const server_prompt & prompt) {
    try {
        return prompt.tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return {};
    }
}

// in bytes, the checkpoints of a prompt in a file
static uint64_t disk_checkpoints_size(const server_prompt & prompt) {
    uint64_t res = 0;

    for (const auto & ckpt : prompt.checkpoints) {
        res += (uint64_t) sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    return res;
}

// in bytes, the file of a state, from the sizes of its parts
static uint64_t disk_file_size(const server_prompt & prompt, size_t size_tokens, size_t size_main, size_t size_drft) {
    return (uint64_t) sizeof(server_cache_disk_header) + size_tokens + size_main + size_drft + disk_checkpoints_size(prompt);
}

bool server_prompt_cache_disk_fits_memory(uint64_t size_needed, uint64_t size_available) {
    if (size_needed > MAX_ADDRESSABLE_SIZE) {
        return false;
    }
    if (size_available == UINT64_MAX) {
        return true;
    }
    // a fifth of the available memory is kept as a margin: the value of the kernel is an estimate, and other processes keep allocating
    return size_needed <= size_available - size_available / 5;
}

bool server_prompt_cache_disk::check_save_pre(const server_prompt & prompt, size_t size_main, size_t size_drft, bool lora_ok, std::vector<char> & tokens_data) {
    const auto & tokens = prompt.tokens;

    if (!lora_ok) {
        stats.n_skips_lora++;
        SRV_INF(" - prompt with %zu tokens was processed with another lora config, not saving it to disk\n", tokens.size());
        return false;
    }

    if (tokens.empty() || size_main == 0) {
        return false;
    }

    tokens_data = serialize_tokens(prompt);
    if (tokens_data.empty()) {
        return false;
    }

    if (tokens_data.size() > MAX_TOKENS_BYTES_UNKNOWN_MEM && available_memory() == UINT64_MAX) {
        stats.n_skips_memory++;
        SRV_WRN(" - prompt tokens size %.3f MiB exceeds %.3f MiB limit, skipping\n",
                tokens_data.size() / (1024.0 * 1024.0), MAX_TOKENS_BYTES_UNKNOWN_MEM / (1024.0 * 1024.0));
        return false;
    }

    const uint64_t size_file = disk_file_size(prompt, tokens_data.size(), size_main, size_drft);

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    return true;
}

server_cache_disk_check server_prompt_cache_disk::check_save(const server_prompt & prompt, size_t size_main, size_t size_drft, bool lora_ok) {
    std::vector<char> tokens_data;
    if (!check_save_pre(prompt, size_main, size_drft, lora_ok, tokens_data)) {
        return SERVER_CACHE_DISK_SKIP;
    }

    server_cache_disk_lock guard(lock);
    refresh();

    const std::string name = make_name(compat, prompt.tokens.get_hash());

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return SERVER_CACHE_DISK_EXISTS;
        }
    }

    return SERVER_CACHE_DISK_WRITE;
}

bool server_prompt_cache_disk::check_memory(size_t size_needed) {
    const uint64_t size_available = available_memory();

    if (server_prompt_cache_disk_fits_memory(size_needed, size_available)) {
        return true;
    }

    stats.n_skips_memory++;
    if (size_available == UINT64_MAX || size_needed > MAX_ADDRESSABLE_SIZE) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds %.3f MiB addressable memory, skipping\n",
                size_needed / (1024.0 * 1024.0), (double) MAX_ADDRESSABLE_SIZE / (1024.0 * 1024.0));
    } else {
        SRV_WRN(" - prompt state size %.3f MiB does not fit in the %.3f MiB of available memory, skipping\n",
                size_needed / (1024.0 * 1024.0), size_available / (1024.0 * 1024.0));
    }

    return false;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state, bool lora_ok) {
    std::vector<char> tokens_data;
    if (!check_save_pre(state.prompt, state.data.main.size(), state.data.drft.size(), lora_ok, tokens_data)) {
        return false;
    }

    server_cache_disk_lock guard(lock);
    refresh();

    return write_locked(state, tokens_data);
}

bool server_prompt_cache_disk::write(const server_prompt_cache_state & state) {
    if (state.prompt.tokens.empty() || state.data.main.empty()) {
        return false;
    }

    const std::vector<char> tokens_data = serialize_tokens(state.prompt);
    if (tokens_data.empty()) {
        return false;
    }

    server_cache_disk_lock guard(lock);
    refresh();

    return write_locked(state, tokens_data);
}

bool server_prompt_cache_disk::write_locked(const server_prompt_cache_state & state, const std::vector<char> & tokens_data) {
    const auto & tokens = state.prompt.tokens;
    const std::string name = make_name(compat, tokens.get_hash());

    server_cache_disk_header header;
    header.n_tokens         = tokens.size();
    header.n_checkpoints    = state.prompt.checkpoints.size();
    header.size_tokens      = tokens_data.size();
    header.size_main        = state.data.main.size();
    header.size_drft        = state.data.drft.size();
    header.size_checkpoints = disk_checkpoints_size(state.prompt);

    const uint64_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    // normally checked by check_save(), which counts the skip
    if ((limit_size > 0 && size_file > limit_size) ||
            (header.size_tokens > MAX_TOKENS_BYTES_UNKNOWN_MEM && available_memory() == UINT64_MAX)) {
        return false;
    }

    for (auto it = entries.begin(); it != entries.end();) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return true;
        }

        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() + size_file > limit_size) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;
    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        for (const auto & ckpt : state.prompt.checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        out.flush();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            out.close();
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    entries.push_back(std::move(entry));

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        // don't trash large prompts
        if (n_prefix_cur < 0.25f * n_cur) {
            continue;
        }

        if (n_prefix_cur > n_prefix_best) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state) {
    // the lock is taken only if the files that are known so far have a match
    if (find(tokens, n_prefix_min, n_tokens_max) == entries.end()) {
        return false;
    }

    server_cache_disk_lock guard(lock);
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    // the state is read into memory as a whole
    const uint64_t size_available = available_memory();
    if (!server_prompt_cache_disk_fits_memory(it->size, size_available)) {
        if (size_available == UINT64_MAX || it->size > MAX_ADDRESSABLE_SIZE) {
            SRV_WRN(" - saved prompt state size %.3f MiB exceeds %.3f MiB addressable memory, not loading '%s'\n",
                    it->size / (1024.0 * 1024.0), (double) MAX_ADDRESSABLE_SIZE / (1024.0 * 1024.0), it->name.c_str());
        } else {
            SRV_WRN(" - saved prompt state size %.3f MiB does not fit in the %.3f MiB of available memory, not loading '%s'\n",
                    it->size / (1024.0 * 1024.0), size_available / (1024.0 * 1024.0), it->name.c_str());
        }
        return false;
    }

    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);
        if (!in.is_open()) {
            // a file that cannot be opened now can still be a valid file
            SRV_WRN("cannot open '%s'\n", it->name.c_str());
            return false;
        }

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header_opt = read_header(in, compat, has_mtmd, size_available, cur);
        if (!header_opt) {
            return false;
        }
        const auto & header = *header_opt;

        res.prompt.tokens = std::move(cur.tokens);

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.main.data(), header.size_main);
        read_bytes(in, res.data.drft.data(), header.size_drft);

        // the sizes are checked one by one: their sum can wrap
        uint64_t size_checkpoints_rest = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));

            for (const uint64_t size : { uint64_t(sizeof(ckpt_header)), ckpt_header.size_tgt, ckpt_header.size_dft, ckpt_header.size_spec }) {
                if (size > size_checkpoints_rest) {
                    throw std::runtime_error("invalid checkpoint size");
                }
                size_checkpoints_rest -= size;
            }

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }

        if (size_checkpoints_rest != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->tokens.size(), it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params) {
    std::string buf;

    compat_add(buf, (uint32_t) LLAMA_STATE_SEQ_VERSION);

    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (int32_t) params.cache_type_k);
    compat_add(buf, (int32_t) params.cache_type_v);
    compat_add(buf, (uint8_t) params.swa_full);

    compat_add(buf, params.rope_freq_base);
    compat_add(buf, params.rope_freq_scale);
    compat_add(buf, (int32_t) params.rope_scaling_type);
    compat_add(buf, params.yarn_ext_factor);
    compat_add(buf, params.yarn_attn_factor);
    compat_add(buf, params.yarn_beta_fast);
    compat_add(buf, params.yarn_beta_slow);
    compat_add(buf, params.yarn_orig_ctx);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

size_t server_prompt_cache::state_size(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) const {
    size_t res = state_size_tgt + state_size_dft;

    for (const auto & ckpt : prompt.checkpoints) {
        res += ckpt->size();
    }

    return res;
}

bool server_prompt_cache::over_limit(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) const {
    return limit_size > 0 && state_size(prompt, state_size_tgt, state_size_dft) > limit_size;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    const size_t state_size_new = state_size(prompt, state_size_tgt, state_size_dft);

    // skip over-limit entries to avoid disturbing the cache
    if (over_limit(prompt, state_size_tgt, state_size_dft)) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

bool server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    // the lora config is not a part of the prompt hash, the disk only holds the states made with the one at startup
    return disk && disk->save(state, are_lora_equal(state.prompt.lora, lora_disk));
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    save_to_disk(states.front());
    states.pop_front();
}

void server_prompt_cache::load_from_disk(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) {
    if (lora_should_clear_cache(lora_disk, lora_new)) {
        return;
    }

    size_t lcp_best = lora_should_clear_cache(prompt.lora, lora_new) ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    for (const auto & state : states) {
        if (!lora_should_clear_cache(state.prompt.lora, lora_new)) {
            lcp_best = std::max(lcp_best, state.prompt.tokens.get_common_prefix(tokens_new));
        }
    }

    server_prompt_cache_state state;
    if (disk->load(tokens_new, lcp_best, n_ctx_slot, state)) {
        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
        state.prompt.lora = lora_disk;
        states.push_back(std::move(state));
    }
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot) {
    const size_t n_states = states.size();

    if (disk) {
        load_from_disk(prompt, tokens_new, lora_new, n_ctx_slot);
    }

    // load_from_disk() adds the state that it read at the end of the list
    const auto it_disk = states.size() == n_states + 1 ? std::prev(states.end()) : states.end();

    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    // a state from the disk enters the RAM cache only when the slot selects it: an unselected one must not count against the RAM cache limit
    // - the selected one leaves the list below
    // - the other one is dropped at the end
    const bool from_disk = it_best != states.end() && it_best == it_disk;

    // a state that failed to restore is dropped too, a retry reads the file again
    auto restore_failed = [&]() {
        if (it_disk != states.end()) {
            states.erase(it_disk);
        }
        return false;
    };

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return restore_failed();
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return restore_failed();
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    // the state from the disk was not selected, it must not count against the RAM cache limit
    if (!from_disk && it_disk != states.end()) {
        states.erase(it_disk);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
