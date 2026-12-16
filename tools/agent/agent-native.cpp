#include "agent-native.h"
#include "ui.h"

#include <cpp-httplib/httplib.h>

void agent_native_ui_paths(std::unordered_set<std::string> & paths) {
    for (const auto & asset : llama_ui_get_assets()) {
        paths.insert("/" + asset.name);
    }
}

void agent_native_register_ui(httplib::Server & srv, const std::string & prefix, const std::string & entry) {
#if defined(LLAMA_UI_HAS_ASSETS)
    static auto handle_gzip_header = [](const httplib::Request & req, httplib::Response & res) {
        if (!llama_ui_use_gzip()) {
            // no gzip build, skip
            return true;
        }
        if (req.get_header_value("Accept-Encoding").find("gzip") == std::string::npos) {
            res.status = 415; // unsupported media type
            res.set_content("Error: gzip is not supported by this browser", "text/plain");
            return false;
        } else {
            res.set_header("Content-Encoding", "gzip");
        }
        return true;
    };

    // Hashed assets never change under a given name, so they can be cached forever.
    // `index.html` is the exception: its name is stable while its contents change on
    // every build, and it is what names the hashed asset versions the UI loads.
    static constexpr auto cache_immutable  = "public, max-age=31536000, immutable";
    static constexpr auto cache_revalidate = "no-cache";

    // Serves an asset with ETag/304 handling, under the given caching policy.
    auto serve_asset_cached = [](const std::string & name, bool isolation, const char * cache_control) {
        return [name, isolation, cache_control](const httplib::Request & req, httplib::Response & res) {
            if (!handle_gzip_header(req, res)) {
                return true; // returns error message
            }
            const llama_ui_asset * a = llama_ui_find_asset(name);
            if (!a) { res.status = 404; return false; }
            res.set_header("ETag", a->etag);
            if (const std::string & inm = req.get_header_value("If-None-Match");
                !inm.empty() && (inm == a->etag || inm == std::string("W/") + a->etag)) {
                res.status = 304;
                return false;
            }
            if (isolation) {
                // credentialless, not require-corp: remote images such as MCP server icons
                // load straight from their host, without credentials
                res.set_header("Cross-Origin-Embedder-Policy", "credentialless");
                res.set_header("Cross-Origin-Opener-Policy",   "same-origin");
            }
            res.set_header("Cache-Control", cache_control);
            res.set_content(reinterpret_cast<const char*>(a->data), a->size, a->type.c_str());
            return false;
        };
    };

    auto serve_asset_nocache = [](const std::string & name) {
        return [name](const httplib::Request & req, httplib::Response & res) {
            if (!handle_gzip_header(req, res)) {
                return true; // returns error message
            }
            const llama_ui_asset * a = llama_ui_find_asset(name);
            if (!a) {
                res.status = 404;
                return false;
            }
            res.set_header("Cache-Control", "no-cache");
            res.set_content(reinterpret_cast<const char*>(a->data), a->size, a->type.c_str());
            return false;
        };
    };

    // main index file -- revalidated, so a new build is picked up on the next load
    srv.Get(prefix + entry, serve_asset_cached("index.html", true, cache_revalidate));
    if (entry == "/") {
        srv.Get(prefix + "/index.html", serve_asset_cached("index.html", true, cache_revalidate));
    }

    // All remaining assets registered directly from the embedded asset table.
    // PWA revalidation files (service workers, manifest, version.json) use no-cache;
    // everything else is immutable.
    static const std::unordered_set<std::string> no_cache_names = {
        "service-worker.js",
        "sw.js",
        "manifest.webmanifest",
        "_app/version.json",
        "build.json"
    };

    for (const auto & a : llama_ui_get_assets()) {
        if (a.name == "index.html") continue;
        if (no_cache_names.count(a.name)) {
            srv.Get(prefix + "/" + a.name, serve_asset_nocache(a.name));
        } else {
            srv.Get(prefix + "/" + a.name, serve_asset_cached(a.name, false, cache_immutable));
        }
    }
#else
    (void) srv;
    (void) prefix;
    (void) entry;
#endif
}
