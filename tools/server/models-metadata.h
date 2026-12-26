// models-metadata: the /models response carries the grammar a route profile is written in, and the
// oracle that recognizes it. Header only, no exceptions: a key outside the grammar is a warning.
#pragma once

#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "models-metadata-table.h"

namespace models_metadata {

struct warning {
    std::string path;
    std::string message;
};

struct spec {
    std::set<std::string> types;
    std::vector<std::string> values;  // enum, empty when unconstrained
    bool nullable = false;
};

class grammar {
  public:
    explicit grammar(const std::string & table) {
        std::istringstream lines(table);
        std::string line;
        while (std::getline(lines, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::vector<std::string> fields;
            std::istringstream cells(line);
            std::string cell;
            while (std::getline(cells, cell, '\t')) {
                fields.push_back(cell);
            }
            while (fields.size() < 4) {
                fields.emplace_back();
            }
            spec & entry = paths_[fields[0]];
            std::istringstream types(fields[1]);
            std::string type;
            while (std::getline(types, type, '|')) {
                if (!type.empty()) {
                    entry.types.insert(type);
                }
            }
            if (entry.types.empty()) {
                entry.types.insert("any");
            }
            entry.nullable = entry.nullable || fields[3].find("nullable") != std::string::npos;
            std::istringstream values(fields[2]);
            std::string value;
            while (std::getline(values, value, ',')) {
                if (!value.empty()) {
                    entry.values.push_back(value);
                }
            }
        }
    }

    std::vector<warning> check(const nlohmann::json & document, const std::string & root = "") const {
        std::vector<warning> warnings;
        walk(document, root, root, warnings);
        return warnings;
    }

    std::vector<warning> check_listing_item(const nlohmann::json & item) const {
        if (!item.is_object() || !item.contains("describedby")) {
            return {};
        }
        return check(item.at("describedby"), "describedby");
    }

    bool known(const std::string & path) const { return paths_.count(path) != 0; }

  private:
    std::map<std::string, spec> paths_;

    static std::string json_type(const nlohmann::json & value) {
        if (value.is_null()) {
            return "null";
        }
        if (value.is_boolean()) {
            return "boolean";
        }
        if (value.is_number_integer()) {
            return "integer";
        }
        if (value.is_number()) {
            return "number";
        }
        if (value.is_string()) {
            return "string";
        }
        if (value.is_array()) {
            return "array";
        }
        return "object";
    }

    static std::string join(const std::set<std::string> & items) {
        std::string out;
        for (const auto & item : items) {
            out += (out.empty() ? "" : " or ") + item;
        }
        return out;
    }

    void walk(const nlohmann::json & value, const std::string & doc, const std::string & grammar_path,
              std::vector<warning> & warnings) const {
        const auto found = paths_.find(grammar_path);
        if (found != paths_.end()) {
            const spec & entry = found->second;
            if (value.is_null()) {
                if (!entry.nullable) {
                    warnings.push_back({doc.empty() ? "(document)" : doc, "null where a value is expected"});
                }
                return;
            }
            const std::string got = json_type(value);
            if (entry.types.count("any") == 0 && entry.types.count(got) == 0 &&
                !(got == "integer" && entry.types.count("number") != 0)) {
                warnings.push_back({doc, "expected " + join(entry.types) + ", got " + got});
                return;
            }
            if (!entry.values.empty() && value.is_primitive()) {
                const std::string text = value.is_string() ? value.get<std::string>() : value.dump();
                bool allowed = false;
                for (const auto & candidate : entry.values) {
                    allowed = allowed || candidate == text;
                }
                if (!allowed) {
                    warnings.push_back({doc, "value " + text + " is outside the grammar's enum"});
                }
            }
        }

        if (value.is_array()) {
            for (const auto & item : value) {
                walk(item, doc, grammar_path, warnings);
            }
            return;
        }
        if (!value.is_object()) {
            return;
        }
        for (const auto & member : value.items()) {
            const std::string & key = member.key();
            if (key.rfind("x-", 0) == 0) {
                continue;
            }
            const std::string doc_child = doc.empty() ? key : doc + "." + key;
            const std::string grammar_child = grammar_path.empty() ? key : grammar_path + "." + key;
            if (known(grammar_child)) {
                walk(member.value(), doc_child, grammar_child, warnings);
            } else if (known(grammar_path + ".*")) {
                walk(member.value(), doc_child, grammar_path + ".*", warnings);
            } else {
                warnings.push_back({doc_child, "unknown member (not in models-metadata v0)"});
            }
        }
    }
};

// The grammar the server advertises, parsed once.
inline const grammar & table() {
    static const grammar parsed(MODELS_METADATA_GRAMMAR);
    return parsed;
}

// The OCI content descriptor a /models item carries: where the grammar is and which revision.
inline nlohmann::json describedby() {
    return nlohmann::json::array({nlohmann::json{
        {"mediaType", "text/tab-separated-values"},
        {"digest", MODELS_METADATA_DIGEST},
        {"size", MODELS_METADATA_SIZE},
        {"urls", nlohmann::json::array({MODELS_METADATA_URL})},
    }});
}

// Attach the descriptor to one /models item and return what the grammar does not recognize.
// Never throws: the item is served as built, and the caller decides how to report the warnings.
inline std::vector<warning> attach(nlohmann::json & model_info) {
    model_info["describedby"] = describedby();
    return table().check_listing_item(model_info);
}

}  // namespace models_metadata
