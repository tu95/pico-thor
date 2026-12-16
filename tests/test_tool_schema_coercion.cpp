#include "../src/http/qwen4_chat.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace {

using pico_http::ojson;

bool exact_equal(const ojson& actual, const ojson& expected) {
    // nlohmann JSON parses non-negative JSON integers as unsigned, while the
    // coercion code stores converted values as signed int64_t.  Treat both as
    // the same integer category; the values themselves are still compared.
    const bool actual_int = actual.is_number_integer() || actual.is_number_unsigned();
    const bool expected_int = expected.is_number_integer() || expected.is_number_unsigned();
    if (actual_int && expected_int) return actual == expected;
    if (actual.type() != expected.type()) return false;
    switch (actual.type()) {
        case ojson::value_t::object:
            if (actual.size() != expected.size()) return false;
            for (auto ai = actual.begin(), ei = expected.begin();
                 ai != actual.end() && ei != expected.end(); ++ai, ++ei) {
                if (ai.key() != ei.key()) return false;
                if (!exact_equal(ai.value(), ei.value())) return false;
            }
            return true;
        case ojson::value_t::array:
            if (actual.size() != expected.size()) return false;
            for (size_t i = 0; i < actual.size(); ++i) {
                if (!exact_equal(actual[i], expected[i])) return false;
            }
            return true;
        default:
            return actual == expected;
    }
}


bool check_xml_tool_call_cases(const ojson& tools) {
    size_t passed = 0;
    size_t total = 0;

    auto report = [&](const std::string& name, bool ok, const std::string& detail) {
        std::cout << name << ": " << (ok ? "PASS" : "FAIL") << "\n";
        if (!ok) std::cout << "  " << detail << "\n";
        passed += ok ? 1 : 0;
        ++total;
    };

    // The XML parser must not eagerly turn a numeric-looking string into a
    // JSON number before the request tool schema is applied.
    const std::string numeric_xml =
        "<tool_call>\n"
        "<function=get_criminal>\n"
        "<parameter=criminalId>\n"
        "900000030\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";
    const ojson xml_tools = ojson::array({
        ojson{
            {"type", "function"},
            {"function", ojson{
                {"name", "get_criminal"},
                {"parameters", ojson{
                    {"type", "object"},
                    {"properties", ojson{{"criminalId", ojson{{"type", "string"}}}}},
                    {"required", ojson::array({"criminalId"})},
                }},
            }},
        },
    });

    auto calls = pico_http::parse_tool_calls_from_text(numeric_xml);
    bool raw_ok = calls.size() == 1 && calls[0].name == "get_criminal" &&
                  calls[0].arguments.contains("criminalId") &&
                  calls[0].arguments["criminalId"].is_string() &&
                  calls[0].arguments["criminalId"].get<std::string>() == "900000030";
    report("xml_numeric_string_raw_parse", raw_ok, "XML parser returned non-string criminalId");

    pico_http::ParsedAssistantOutput output;
    output.tool_calls = calls;
    pico_http::normalize_tool_call_argument_types(output, xml_tools);
    bool normalized_ok =
        output.tool_calls.size() == 1 &&
        output.tool_calls[0].arguments["criminalId"].is_string() &&
        output.tool_calls[0].arguments["criminalId"].get<std::string>() == "900000030";
    report("xml_numeric_string_normalized", normalized_ok, "numeric string was not preserved");

    // A nested JSON value arrives as XML text and should be parsed into a
    // container and then coerced using its child schema.
    const std::string nested_xml =
        "<tool_call>\n"
        "<function=case_09_nested_object_integer>\n"
        "<parameter=value>\n"
        "{\"count\":\"42\"}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";
    auto nested_calls = pico_http::parse_tool_calls_from_text(nested_xml);
    pico_http::ParsedAssistantOutput nested_output;
    nested_output.tool_calls = nested_calls;
    pico_http::normalize_tool_call_argument_types(nested_output, tools);
    bool nested_ok =
        nested_output.tool_calls.size() == 1 &&
        nested_output.tool_calls[0].arguments.contains("value") &&
        nested_output.tool_calls[0].arguments["value"].is_object() &&
        nested_output.tool_calls[0].arguments["value"].contains("count") &&
        exact_equal(nested_output.tool_calls[0].arguments["value"]["count"], ojson(42));
    report("xml_nested_object_coercion", nested_ok, "nested XML object did not coerce count to integer");

    std::cout << "XML SUMMARY: " << passed << "/" << total << " passed\n";
    return passed == total;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test_tool_schema_coercion <tool_schema_coercion_cases.json>\n";
        return 2;
    }

    std::ifstream input(argv[1]);
    if (!input) {
        std::cerr << "failed to open " << argv[1] << "\n";
        return 2;
    }
    const std::string text((std::istreambuf_iterator<char>(input)),
                            std::istreambuf_iterator<char>());
    const ojson spec = ojson::parse(text);
    const ojson& tools = spec.at("tools");
    const ojson& cases = spec.at("cases");

    size_t passed = 0;
    size_t total = 0;
    for (const auto& item : cases) {
        const ojson& raw = item.at("raw");
        const ojson expected = item.at("expected");

        // XML tool parameters reach parse_parameters_xml() as raw text.  For
        // object/array cases, test both the direct JSON form and the JSON-text
        // form so the string-to-container conversion path is covered too.
        std::vector<std::pair<std::string, ojson>> variants;
        variants.emplace_back("json", raw);
        if (raw.is_object() || raw.is_array()) {
            variants.emplace_back("text", ojson(raw.dump()));
        }

        for (const auto& [mode, value] : variants) {
            pico_http::ParsedAssistantOutput output;
            pico_http::ParsedToolCall call;
            call.name = item.at("tool").get<std::string>();
            call.arguments = ojson::object();
            call.arguments["value"] = value;
            output.tool_calls.push_back(call);

            pico_http::normalize_tool_call_argument_types(output, tools);
            const ojson actual = output.tool_calls.at(0).arguments.at("value");
            const bool ok = exact_equal(actual, expected);
            const std::string label = item.at("name").get<std::string>() + " [" + mode + "]";
            std::cout << label << ": " << (ok ? "PASS" : "FAIL") << "\n";
            if (!ok) {
                std::cout << "  expected: " << expected.dump() << "\n";
                std::cout << "  actual:   " << actual.dump() << "\n";
            }
            passed += ok ? 1 : 0;
            ++total;
        }
    }

    const bool xml_ok = check_xml_tool_call_cases(tools);
    std::cout << "SUMMARY: " << passed << "/" << total << " passed\n";
    return (passed == total && xml_ok) ? 0 : 1;
}
