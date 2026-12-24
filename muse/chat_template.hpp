#pragma once

#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace muse {

// Canonical Muse-Glimmer-1.5 Special Token IDs (kept header-safe for host unit tests)
inline constexpr int32_t kChatTokBos     = 200000; // <|begin_of_text|>
inline constexpr int32_t kChatTokEos     = 200001; // <|end_of_text|>
inline constexpr int32_t kChatTokEom     = 200007; // <|eom|>
inline constexpr int32_t kChatTokEot     = 200008; // <|eot|>
inline constexpr int32_t kChatTokStart   = 200022; // <|start|>
inline constexpr int32_t kChatTokMessage = 200023; // <|message|>

inline std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

inline std::string esc_ctrl(const std::string& s) {
    std::string r = replace_all(s, "<|", "< |");
    r = replace_all(r, "<image>", "< image>");
    r = replace_all(r, "<video>", "< video>");
    return r;
}

inline std::string esc_header(const std::string& s) {
    std::string r = esc_ctrl(s);
    r = replace_all(r, "\r", " ");
    r = replace_all(r, "\n", " ");
    return r;
}

inline std::string esc_attr(const std::string& s) {
    std::string r = esc_header(s);
    r = replace_all(r, "&", "&amp;");
    r = replace_all(r, "\"", "&quot;");
    r = replace_all(r, "'", "&#39;");
    r = replace_all(r, "<", "&lt;");
    r = replace_all(r, ">", "&gt;");
    return r;
}

inline std::string unesc_attr(const std::string& s) {
    std::string r = replace_all(s, "&quot;", "\"");
    r = replace_all(r, "&#39;", "'");
    r = replace_all(r, "&lt;", "<");
    r = replace_all(r, "&gt;", ">");
    r = replace_all(r, "&amp;", "&");
    return r;
}

inline std::string trim_ascii(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

inline std::string extract_text_content(const nlohmann::json& content,
                                        std::vector<nlohmann::json>* out_images = nullptr) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string out;
        for (const auto& part : content) {
            if (!part.is_object()) continue;
            std::string pt = part.value("type", "");
            if (pt == "image" || pt == "input_image" || pt == "image_url") {
                out += "<|patch|>";
                if (out_images) out_images->push_back(part);
            } else if (pt == "video" || pt == "input_video" || pt == "video_url") {
                out += "<|video|>";
            } else if (pt == "text" || pt == "input_text" || pt == "output_text") {
                if (part.contains("text") && part["text"].is_string()) {
                    out += esc_ctrl(part["text"].get<std::string>());
                }
            }
        }
        return out;
    }
    return "";
}

inline std::string render_content_escaped(const nlohmann::json& content,
                                          std::vector<nlohmann::json>* out_images = nullptr) {
    if (content.is_string()) return esc_ctrl(content.get<std::string>());
    return extract_text_content(content, out_images);
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline std::string render_atem_call(const nlohmann::json& tc) {
    std::string fn_name;
    nlohmann::json args_val = nlohmann::json::object();
    if (tc.contains("function") && tc["function"].is_object()) {
        const auto& fn = tc["function"];
        if (fn.contains("name") && fn["name"].is_string()) fn_name = fn["name"].get<std::string>();
        if (fn.contains("arguments")) args_val = fn["arguments"];
    } else {
        if (tc.contains("name") && tc["name"].is_string()) fn_name = tc["name"].get<std::string>();
        if (tc.contains("arguments")) args_val = tc["arguments"];
    }

    nlohmann::json args_obj = nlohmann::json::object();
    if (args_val.is_object()) {
        args_obj = args_val;
    } else if (args_val.is_string()) {
        std::string s = args_val.get<std::string>();
        if (!s.empty()) {
            auto parsed = nlohmann::json::parse(s, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
                args_obj = std::move(parsed);
            }
        }
    }

    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(fn_name) + "\">\n";
    for (auto it = args_obj.begin(); it != args_obj.end(); ++it) {
        out += "<atem:parameter name=\"" + esc_attr(it.key()) + "\">";
        const auto& v = it.value();
        if (v.is_boolean()) {
            out += v.get<bool>() ? "true" : "false";
        } else if (v.is_null()) {
            out += "null";
        } else if (v.is_object() || v.is_array()) {
            out += esc_ctrl(v.dump());
        } else if (v.is_string()) {
            out += esc_ctrl(v.get<std::string>());
        } else {
            out += esc_ctrl(v.dump());
        }
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

inline std::string render_fn_line(const std::string& name, const nlohmann::json& fn, bool deferred) {
    std::string desc;
    if (fn.is_object() && fn.contains("description") && fn["description"].is_string()) {
        desc = fn["description"].get<std::string>();
    }
    if (deferred) {
        desc = (desc.empty() ? "" : desc + " ") + "[deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + esc_ctrl(nlohmann::json(name).dump()) +
               ", \"description\": " + esc_ctrl(nlohmann::json(desc).dump()) +
               ", \"defer_loading\": true}";
    }
    nlohmann::json p = (fn.is_object() && fn.contains("parameters") && fn["parameters"].is_object())
                           ? fn["parameters"]
                           : nlohmann::json::object();
    std::string p_str;
    if (p.empty()) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (!p.contains("additionalProperties")) {
        std::string dumped = p.dump();
        if (!dumped.empty() && dumped.back() == '}') {
            dumped.pop_back();
            p_str = dumped + ", \"additionalProperties\": false}";
        } else {
            p_str = dumped;
        }
    } else {
        p_str = p.dump();
    }
    return "\n{\"name\": " + esc_ctrl(nlohmann::json(name).dump()) +
           ", \"description\": " + esc_ctrl(nlohmann::json(desc).dump()) +
           ", \"parameters\": " + esc_ctrl(p_str) + "}";
}

inline std::string render_tool_defs(const nlohmann::json& tools) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
    out += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string meta;
    std::string fns;
    bool loose = false;

    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        std::string ttype = tool.value("type", "");
        if (ttype == "namespace") {
            bool ns_deferred = tool.value("defer_loading", false);
            std::string ns_name = tool.value("name", "");
            std::string ns_desc = tool.value("description", "");
            nlohmann::json members = (tool.contains("tools") && tool["tools"].is_array())
                                         ? tool["tools"]
                                         : nlohmann::json::array();
            bool has_t = false, has_f = false;
            for (const auto& m : members) {
                const auto& mfn = (m.is_object() && m.contains("function") && m["function"].is_object()) ? m["function"] : m;
                bool is_explicit_false = mfn.is_object() && mfn.contains("defer_loading") &&
                                         mfn["defer_loading"].is_boolean() && !mfn["defer_loading"].get<bool>();
                if (is_explicit_false) has_f = true;
                else has_t = true;
            }
            if (ns_deferred) {
                ns_desc = (ns_desc.empty() ? "" : ns_desc + " ") + "[deferred: use tool_search to discover functions]";
            }
            meta += "\n{\"name\": " + esc_ctrl(nlohmann::json(ns_name).dump()) +
                    ", \"description\": " + esc_ctrl(nlohmann::json(ns_desc).dump()) +
                    (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            for (const auto& m : members) {
                const auto& mfn = (m.is_object() && m.contains("function") && m["function"].is_object()) ? m["function"] : m;
                if (!mfn.is_object()) continue;
                bool is_explicit_false = mfn.contains("defer_loading") &&
                                         mfn["defer_loading"].is_boolean() && !mfn["defer_loading"].get<bool>();
                bool eager = has_t && has_f && is_explicit_false;
                if (!ns_deferred || eager) {
                    bool fn_def = ns_deferred ? (!eager) : mfn.value("defer_loading", false);
                    fns += render_fn_line(ns_name + "." + mfn.value("name", ""), mfn, fn_def);
                }
            }
        } else {
            const auto& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
            if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) continue;
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            fns += render_fn_line(fn["name"].get<std::string>(), fn, fn.value("defer_loading", false));
        }
    }

    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

inline std::string render_valid_recipients(const nlohmann::json& tools) {
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    std::string out = "Use the appropriate recipient for each message:\n\n";
    out += "- \"self\": private reasoning and tool planning.\n";
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";

    if (tools.is_array() && !tools.empty()) {
        std::string first_loose;
        std::set<std::string> sorted_names;
        for (const auto& tool : tools) {
            if (!tool.is_object()) continue;
            if (tool.value("type", "") == "namespace") {
                std::string ns_name = tool.value("name", "");
                if (!ns_name.empty()) sorted_names.insert(ns_name + ".*");
            } else if (first_loose.empty()) {
                const auto& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
                if (fn.is_object() && fn.contains("name") && fn["name"].is_string()) {
                    first_loose = fn["name"].get<std::string>();
                    sorted_names.insert("[func_name] (e.g., " + first_loose + ")");
                }
            }
        }
        for (const auto& name : sorted_names) {
            recipients.push_back("\"" + esc_header(name) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }

    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

// Exact Muse-Glimmer-1.5 chat_template.jinja renderer (text + tools + response_format + reasoning_effort)
inline std::string render_muse_chat_prompt(const nlohmann::json& messages,
                                           const std::string& reasoning_effort,
                                           const nlohmann::json& tools,
                                           const nlohmann::json& response_format,
                                           std::vector<nlohmann::json>* out_images,
                                           const std::string& current_date = "2026-12-19") {
    std::string eff = to_lower_ascii(reasoning_effort);
    int strength = 8;
    if (eff == "low" || eff == "none" || eff == "minimal" || eff.empty()) strength = 8;
    else if (eff == "medium")                                             strength = 32;
    else if (eff == "high")                                               strength = 256;
    else if (eff == "xhigh" || eff == "max")                              strength = 512;
    else                                                                  strength = 8; // default low

    std::string user_sys;
    std::vector<nlohmann::json> sys_imgs;
    size_t start_idx = 0;
    if (messages.is_array() && !messages.empty() && messages[0].is_object()) {
        std::string r0 = messages[0].value("role", "");
        if (r0 == "system" || r0 == "developer") {
            user_sys = render_content_escaped(messages[0].value("content", nlohmann::json("")),
                                              out_images ? &sys_imgs : nullptr);
            user_sys = replace_all(user_sys, "Reasoning effort", "Reasoning strength");
            user_sys = replace_all(user_sys, "Reasoning Effort", "Reasoning Strength");
            user_sys = replace_all(user_sys, "reasoning effort", "reasoning strength");
            user_sys = replace_all(user_sys, "REASONING EFFORT", "REASONING STRENGTH");
            start_idx = 1;
        }
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!current_date.empty()) {
        sys_parts.push_back("Current date: " + current_date + ".");
    }
    if (!user_sys.empty()) {
        sys_parts.push_back(user_sys);
        if (out_images) out_images->insert(out_images->end(), sys_imgs.begin(), sys_imgs.end());
    }
    const bool has_tools = tools.is_array() && !tools.empty();
    if (has_tools) {
        sys_parts.push_back(render_tool_defs(tools));
    }
    if (response_format.is_object() && response_format.value("type", "") == "json_schema" &&
        response_format.contains("json_schema") && response_format["json_schema"].is_object() &&
        response_format["json_schema"].contains("schema") && response_format["json_schema"]["schema"].is_object()) {
        sys_parts.push_back(
            "In your final response to the user's latest message the output must adhere to the following json schema: " +
            esc_ctrl(response_format["json_schema"]["schema"].dump()));
    }
    if (to_lower_ascii(user_sys).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    }
    sys_parts.push_back(render_valid_recipients(has_tools ? tools : nlohmann::json::array()));

    std::string prompt = "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) prompt += "\n\n";
        prompt += sys_parts[i];
    }
    prompt += "<|eot|>";

    // Pre-index tool_call_id -> function.name across all messages for role=="tool" resolution
    std::unordered_map<std::string, std::string> tc_id_to_name;
    if (messages.is_array()) {
        for (const auto& m : messages) {
            if (!m.is_object() || !m.contains("tool_calls") || !m["tool_calls"].is_array()) continue;
            for (const auto& tc : m["tool_calls"]) {
                if (!tc.is_object()) continue;
                std::string id = tc.value("id", "");
                std::string fn_name;
                if (tc.contains("function") && tc["function"].is_object()) {
                    fn_name = tc["function"].value("name", "");
                } else {
                    fn_name = tc.value("name", "");
                }
                if (!id.empty() && !fn_name.empty()) tc_id_to_name[id] = fn_name;
            }
        }
    }

    if (messages.is_array()) {
        for (size_t i = start_idx; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (!m.is_object()) continue;
            std::string role = m.value("role", "user");
            std::string next_role = (i + 1 < messages.size() && messages[i + 1].is_object())
                                        ? messages[i + 1].value("role", "")
                                        : "";
            std::string end_token = (!next_role.empty() && next_role == role) ? "<|eom|>" : "<|eot|>";
            std::vector<nlohmann::json> body_imgs;
            std::string body = m.contains("content")
                ? render_content_escaped(m["content"], out_images ? &body_imgs : nullptr)
                : "";
            auto append_body_imgs = [&]() {
                if (out_images && !body_imgs.empty()) {
                    out_images->insert(out_images->end(), body_imgs.begin(), body_imgs.end());
                }
            };

            if (role == "system" || role == "developer") {
                append_body_imgs();
                prompt += "<|start|>" + role + "<|message|>" + body + "<|eot|>";
            } else if (role == "user") {
                append_body_imgs();
                prompt += "<|start|>user<|message|>" + body + "<|eot|>";
            } else if (role == "tool") {
                append_body_imgs();
                std::string tname = m.value("name", "");
                if (tname.empty()) {
                    std::string tcid = m.value("tool_call_id", "");
                    auto it = tc_id_to_name.find(tcid);
                    if (it != tc_id_to_name.end()) tname = it->second;
                    else if (!tcid.empty()) tname = tcid;
                    else tname = "tool";
                }
                prompt += "<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" +
                          esc_attr(tname) + "\">\n" + body + "\n</tool_output><|eot|>";
            } else if (role == "assistant") {
                std::string rc;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    rc = esc_ctrl(m["reasoning_content"].get<std::string>());
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    rc = esc_ctrl(m["reasoning"].get<std::string>());
                }
                if (!rc.empty()) {
                    prompt += "<|start|>assistant to=self<|message|>" + rc + "<|eom|>";
                }
                const bool has_tcs = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
                if (has_tcs) {
                    if (!body.empty()) {
                        append_body_imgs();
                        prompt += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    }
                    const auto& tcs = m["tool_calls"];
                    for (size_t k = 0; k < tcs.size(); ++k) {
                        const auto& tc = tcs[k];
                        std::string fn_name;
                        if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
                            fn_name = tc["function"].value("name", "");
                        } else if (tc.is_object()) {
                            fn_name = tc.value("name", "");
                        }
                        prompt += "<|start|>assistant to=" + esc_header(fn_name) + "<|message|>" +
                                  render_atem_call(tc) + ((k + 1 == tcs.size()) ? end_token : "<|eom|>");
                    }
                } else if (!body.empty() || rc.empty()) {
                    if (!body.empty()) append_body_imgs();
                    std::string recipient = m.value("recipient", "user");
                    if (recipient.empty()) recipient = "user";
                    bool end_turn = (recipient == "user")
                                        ? true
                                        : ((recipient == "self" || recipient == "commentary")
                                               ? false
                                               : m.value("end_turn", false));
                    prompt += "<|start|>assistant to=" + esc_header(recipient) + "<|message|>" +
                              body + (end_turn ? "<|eot|>" : "<|eom|>");
                }
            }
        }
    }
    prompt += "<|start|>assistant";
    return prompt;
}

// Backward-compatible overloads
inline std::string render_muse_chat_prompt(const nlohmann::json& messages,
                                           const std::string& reasoning_effort,
                                           const nlohmann::json& tools,
                                           const nlohmann::json& response_format,
                                           const std::string& current_date = "2026-12-19") {
    return render_muse_chat_prompt(messages, reasoning_effort, tools, response_format, nullptr, current_date);
}

inline std::string render_muse_chat_prompt(const nlohmann::json& messages,
                                           const std::string& reasoning_effort = "low",
                                           const std::string& current_date = "2026-12-19") {
    return render_muse_chat_prompt(messages, reasoning_effort, nlohmann::json::array(),
                                   nlohmann::json::object(), nullptr, current_date);
}

// Schema map: tool_name -> (param_name -> json schema type string)
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

inline ToolSchemaMap build_tool_schema_map(const nlohmann::json& tools) {
    ToolSchemaMap out;
    if (!tools.is_array()) return out;
    auto add_fn = [&](const std::string& full_name, const nlohmann::json& fn) {
        if (full_name.empty() || !fn.is_object()) return;
        auto& pmap = out[full_name];
        if (!fn.contains("parameters") || !fn["parameters"].is_object()) return;
        const auto& params = fn["parameters"];
        if (!params.contains("properties") || !params["properties"].is_object()) return;
        for (auto it = params["properties"].begin(); it != params["properties"].end(); ++it) {
            if (!it.value().is_object() || !it.value().contains("type")) continue;
            const auto& tv = it.value()["type"];
            if (tv.is_string()) {
                pmap[it.key()] = tv.get<std::string>();
            } else if (tv.is_array()) {
                for (const auto& elem : tv) {
                    if (elem.is_string() && elem.get<std::string>() != "null") {
                        pmap[it.key()] = elem.get<std::string>();
                        break;
                    }
                }
            }
        }
    };
    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        if (tool.value("type", "") == "namespace") {
            std::string ns_name = tool.value("name", "");
            if (tool.contains("tools") && tool["tools"].is_array()) {
                for (const auto& m : tool["tools"]) {
                    const auto& mfn = (m.is_object() && m.contains("function") && m["function"].is_object()) ? m["function"] : m;
                    if (mfn.is_object() && mfn.contains("name") && mfn["name"].is_string()) {
                        add_fn(ns_name + "." + mfn["name"].get<std::string>(), mfn);
                    }
                }
            }
        } else {
            const auto& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
            if (fn.is_object() && fn.contains("name") && fn["name"].is_string()) {
                add_fn(fn["name"].get<std::string>(), fn);
            }
        }
    }
    return out;
}

inline nlohmann::json coerce_atem_param(const std::string& raw, const std::string& schema_type) {
    if (schema_type == "string") {
        return nlohmann::json(raw);
    }
    std::string tr = trim_ascii(raw);
    if (schema_type == "boolean") {
        std::string lo = to_lower_ascii(tr);
        if (lo == "true") return true;
        if (lo == "false") return false;
        return nlohmann::json(raw);
    }
    if (schema_type == "integer") {
        int64_t iv = 0;
        auto [ptr, ec] = std::from_chars(tr.data(), tr.data() + tr.size(), iv);
        if (ec == std::errc() && ptr == tr.data() + tr.size()) return iv;
        return nlohmann::json(raw);
    }
    if (schema_type == "number") {
        if (!tr.empty()) {
            char* endp = nullptr;
            double dv = std::strtod(tr.c_str(), &endp);
            if (endp == tr.c_str() + tr.size()) return dv;
        }
        return nlohmann::json(raw);
    }
    if (schema_type == "object" || schema_type == "array") {
        auto parsed = nlohmann::json::parse(tr, nullptr, false);
        if (!parsed.is_discarded()) return parsed;
        return nlohmann::json(raw);
    }
    // Unknown schema type: preserve plain strings safely, parse explicit JSON containers/bools/null
    if (tr == "null") return nullptr;
    if (tr == "true") return true;
    if (tr == "false") return false;
    if (!tr.empty() && (tr.front() == '{' || tr.front() == '[')) {
        auto parsed = nlohmann::json::parse(tr, nullptr, false);
        if (!parsed.is_discarded() && (parsed.is_object() || parsed.is_array())) return parsed;
    }
    return nlohmann::json(raw);
}

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

// Parse <atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>
inline bool parse_atem_block(const std::string& text,
                             const std::string& fallback_name,
                             const ToolSchemaMap& schemas,
                             std::vector<ParsedToolCall>& out_calls) {
    bool found_any = false;
    size_t pos = 0;
    const std::string kInvokeOpen = "<atem:invoke";
    const std::string kInvokeClose = "</atem:invoke>";
    const std::string kParamOpen = "<atem:parameter";
    const std::string kParamClose = "</atem:parameter>";

    while ((pos = text.find(kInvokeOpen, pos)) != std::string::npos) {
        size_t tag_end = text.find('>', pos + kInvokeOpen.size());
        if (tag_end == std::string::npos) break;
        std::string hdr = text.substr(pos, tag_end - pos);

        std::string fn_name = fallback_name;
        size_t npos = hdr.find("name=\"");
        if (npos != std::string::npos) {
            size_t vs = npos + 6;
            size_t ve = hdr.find('"', vs);
            if (ve != std::string::npos) fn_name = unesc_attr(hdr.substr(vs, ve - vs));
        }

        size_t body_start = tag_end + 1;
        size_t body_end = text.find(kInvokeClose, body_start);
        size_t next_pos = (body_end == std::string::npos) ? text.size() : body_end + kInvokeClose.size();
        std::string body = text.substr(body_start, (body_end == std::string::npos ? text.size() : body_end) - body_start);

        const std::unordered_map<std::string, std::string>* pschema = nullptr;
        auto sit = schemas.find(fn_name);
        if (sit != schemas.end()) pschema = &sit->second;

        nlohmann::json args = nlohmann::json::object();
        size_t ppos = 0;
        while ((ppos = body.find(kParamOpen, ppos)) != std::string::npos) {
            size_t pt_end = body.find('>', ppos + kParamOpen.size());
            if (pt_end == std::string::npos) break;
            std::string phdr = body.substr(ppos, pt_end - ppos);
            std::string pname;
            size_t pnpos = phdr.find("name=\"");
            if (pnpos != std::string::npos) {
                size_t pvs = pnpos + 6;
                size_t pve = phdr.find('"', pvs);
                if (pve != std::string::npos) pname = unesc_attr(phdr.substr(pvs, pve - pvs));
            }
            size_t val_start = pt_end + 1;
            size_t val_end = body.find(kParamClose, val_start);
            if (val_end == std::string::npos) {
                // Truncated parameter value at EOF/max_tokens
                if (!pname.empty()) {
                    std::string stype;
                    if (pschema) {
                        auto pit = pschema->find(pname);
                        if (pit != pschema->end()) stype = pit->second;
                    }
                    args[pname] = coerce_atem_param(body.substr(val_start), stype);
                }
                break;
            }
            if (!pname.empty()) {
                std::string stype;
                if (pschema) {
                    auto pit = pschema->find(pname);
                    if (pit != pschema->end()) stype = pit->second;
                }
                args[pname] = coerce_atem_param(body.substr(val_start, val_end - val_start), stype);
            }
            ppos = val_end + kParamClose.size();
        }

        if (!fn_name.empty()) {
            out_calls.push_back(ParsedToolCall{fn_name, args.dump()});
            found_any = true;
        }
        pos = next_pos;
    }

    if (!found_any && !fallback_name.empty()) {
        std::string tr = trim_ascii(text);
        if (!tr.empty() && tr.front() == '{' && tr.back() == '}') {
            auto parsed = nlohmann::json::parse(tr, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
                out_calls.push_back(ParsedToolCall{fallback_name, parsed.dump()});
                found_any = true;
            }
        }
    }
    return found_any;
}

// Streaming state machine splitting Muse-Glimmer-1.5 channels:
//   " to=self<|message|>...<|eom|>"
//   "<|start|>assistant to=commentary<|message|>...<|eom|>"
//   "<|start|>assistant to=Read<|message|><atem:function_calls>...</atem:function_calls><|eom|>"
//   "<|start|>assistant to=user<|message|>...<|eot|>"
struct MuseChannelParser {
    enum class State { Header, SelfBody, UserBody, ToolBody, SkipToHeader };
    State state = State::Header;
    std::string header_buf;
    std::string current_recipient;
    std::string tool_buf;
    IncrementalUTF8Decoder utf8;
    ToolSchemaMap schemas;

    void set_tools(const nlohmann::json& tools) {
        schemas = build_tool_schema_map(tools);
    }

    void finish_active_body(std::string& out_reasoning,
                            std::string& out_content,
                            std::vector<ParsedToolCall>& out_tool_calls) {
        std::string rem = utf8.flush();
        if (!rem.empty()) {
            if (state == State::SelfBody) out_reasoning += rem;
            else if (state == State::UserBody) out_content += rem;
            else if (state == State::ToolBody) tool_buf += rem;
        }
        if (state == State::ToolBody && !tool_buf.empty()) {
            if (!parse_atem_block(tool_buf, current_recipient, schemas, out_tool_calls)) {
                out_content += tool_buf;
            }
            tool_buf.clear();
        }
        current_recipient.clear();
    }

    void feed_token(int32_t id, const MuseTokenizer& tok,
                    std::string& out_reasoning,
                    std::string& out_content,
                    std::vector<ParsedToolCall>& out_tool_calls) {
        out_reasoning.clear();
        out_content.clear();
        out_tool_calls.clear();

        if (id == kChatTokEot || id == kChatTokEos) {
            finish_active_body(out_reasoning, out_content, out_tool_calls);
            state = State::SkipToHeader;
            return;
        }
        if (id == kChatTokEom) {
            finish_active_body(out_reasoning, out_content, out_tool_calls);
            header_buf.clear();
            state = State::SkipToHeader;
            return;
        }
        if (id == kChatTokStart) {
            finish_active_body(out_reasoning, out_content, out_tool_calls);
            header_buf.clear();
            state = State::Header;
            return;
        }
        if (id == kChatTokMessage) {
            std::string rec;
            size_t tp = header_buf.find("to=");
            if (tp != std::string::npos) {
                rec = trim_ascii(header_buf.substr(tp + 3));
                // Strip any trailing whitespace-delimited tokens if present
                size_t sp = rec.find_first_of(" \t\r\n");
                if (sp != std::string::npos) rec = rec.substr(0, sp);
            }
            current_recipient = rec;
            if (rec == "self") {
                state = State::SelfBody;
            } else if (rec.empty() || rec == "user" || rec == "commentary") {
                state = State::UserBody;
            } else {
                state = State::ToolBody;
                tool_buf.clear();
            }
            header_buf.clear();
            utf8.reset();
            return;
        }
        if (tok.is_special(id)) return;

        std::string raw = tok.decode_token(id);
        if (state == State::Header) {
            header_buf += raw;
            return;
        }
        if (state == State::SkipToHeader) return;

        std::string clean = utf8.feed(raw);
        if (clean.empty()) return;
        if (state == State::SelfBody) out_reasoning = clean;
        else if (state == State::UserBody) out_content = clean;
        else if (state == State::ToolBody) tool_buf += clean;
    }

    // Backward-compatible 4-arg overload (for existing callers/tests)
    void feed_token(int32_t id, const MuseTokenizer& tok,
                    std::string& out_reasoning, std::string& out_content) {
        std::vector<ParsedToolCall> ignored;
        feed_token(id, tok, out_reasoning, out_content, ignored);
    }

    void flush(std::string& out_reasoning,
               std::string& out_content,
               std::vector<ParsedToolCall>& out_tool_calls) {
        out_reasoning.clear();
        out_content.clear();
        out_tool_calls.clear();
        finish_active_body(out_reasoning, out_content, out_tool_calls);
        state = State::SkipToHeader;
    }
};

} // namespace muse
