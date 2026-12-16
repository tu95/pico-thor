#!/usr/bin/env python3
"""Complex JSON Schema alignment cases for pico tool-call argument coercion.

The expected behavior follows schema-aware JSON Schema coercion rules:
type arrays, enum/const, combinators, nested objects/arrays, additionalProperties,
and prefixItems.

Requires a running pico OpenAI-compatible server with tool support.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Case:
    name: str
    tool: str
    prompt: str
    raw: Any
    expected: Any


def make_tool(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Test tool for schema case {name}.",
            "parameters": {
                "type": "object",
                "properties": {"value": schema},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    make_tool("case_01_type_array_string_null", {"type": ["string", "null"]}),
    make_tool("case_02_type_array_integer_null", {"type": ["integer", "null"]}),
    make_tool("case_03_anyof_string_null", {"anyOf": [{"type": "string"}, {"type": "null"}]}),
    make_tool("case_04_anyof_integer_string", {"anyOf": [{"type": "integer"}, {"type": "string"}]}),
    make_tool("case_05_oneof_number_string", {"oneOf": [{"type": "number"}, {"type": "string"}]}),
    make_tool("case_06_allof_integer_null", {"allOf": [{"type": "integer"}, {"type": "null"}]}),
    make_tool("case_07_enum_string", {"enum": ["A", "B"]}),
    make_tool("case_08_enum_integer", {"enum": [1, 2]}),
    make_tool(
        "case_09_nested_object_integer",
        {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
            "additionalProperties": False,
        },
    ),
    make_tool("case_10_array_items_integer", {"type": "array", "items": {"type": "integer"}}),
    make_tool(
        "case_11_array_items_object",
        {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
                "additionalProperties": False,
            },
        },
    ),
    make_tool("case_12_number_whole_normalized", {"type": "number"}),
    make_tool("case_13_number_trailing_dot", {"type": "number"}),
    make_tool("case_14_boolean_with_spaces", {"type": "boolean"}),
    make_tool(
        "case_15_additional_properties_integer",
        {
            "type": "object",
            "additionalProperties": {"type": "integer"},
        },
    ),
    make_tool(
        "case_16_prefix_items_tuple",
        {
            "type": "array",
            "prefixItems": [
                {"type": "integer"},
                {"type": "string"},
                {"type": "boolean"},
            ],
        },
    ),
    make_tool("case_17_const_string", {"const": "abc"}),
    make_tool(
        "case_18_anyof_object_properties",
        {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                    "additionalProperties": False,
                },
                {"type": "string"},
            ]
        },
    ),
    make_tool(
        "case_19_oneof_array_items",
        {
            "oneOf": [
                {"type": "array", "items": {"type": "integer"}},
                {"type": "string"},
            ]
        },
    ),
    make_tool(
        "case_20_allof_object_properties",
        {
            "allOf": [
                {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                },
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                },
            ]
        },
    ),
    make_tool("case_21_allof_integer", {"allOf": [{"type": "integer"}]}),
    make_tool(
        "case_22_prefix_items_items_non_overlap",
        {
            "type": "array",
            "prefixItems": [{"type": "string"}, {"type": "integer"}],
            "items": {"type": "integer"},
        },
    ),
    make_tool(
        "case_23_root_properties_with_anyof",
        {
            "type": "object",
            "properties": {"root_count": {"type": "integer"}},
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"branch_count": {"type": "integer"}},
                }
            ],
        },
    ),
    make_tool("case_24_null_uppercase", {"type": ["string", "null"]}),
    make_tool(
        "case_25_untyped_properties",
        {"properties": {"count": {"type": "integer"}}},
    ),
    make_tool(
        "case_26_prefix_items_without_type",
        {"prefixItems": [{"type": "integer"}]},
    ),
    make_tool(
        "case_27_properties_plus_additional",
        {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "additionalProperties": {"type": "integer"},
        },
    ),
    make_tool(
        "case_28_nested_allof_in_property",
        {
            "type": "object",
            "properties": {
                "count": {"allOf": [{"type": "integer"}]},
                "name": {"allOf": [{"type": "string"}]},
            },
        },
    ),
]

CASES = [
    Case("type_array_string_null", "case_01_type_array_string_null", "调用 case_01_type_array_string_null，value 为 null。", "null", None),
    Case("type_array_integer_null", "case_02_type_array_integer_null", "调用 case_02_type_array_integer_null，value 为 42。", "42", 42),
    Case("anyof_string_null", "case_03_anyof_string_null", "调用 case_03_anyof_string_null，value 为 8080。", "8080", "8080"),
    Case("anyof_integer_string", "case_04_anyof_integer_string", "调用 case_04_anyof_integer_string，value 为 8080。", "8080", 8080),
    Case("oneof_number_string", "case_05_oneof_number_string", "调用 case_05_oneof_number_string，value 为 3.14。", "3.14", 3.14),
    Case("allof_integer_null", "case_06_allof_integer_null", "调用 case_06_allof_integer_null，value 为 42。", "42", 42),
    Case("enum_string", "case_07_enum_string", "调用 case_07_enum_string，value 为 A。", "A", "A"),
    Case("enum_integer", "case_08_enum_integer", "调用 case_08_enum_integer，value 为 1。", "1", 1),
    Case("nested_object_integer", "case_09_nested_object_integer", '调用 case_09_nested_object_integer，value 为 {"count":"42"}。', {"count": "42"}, {"count": 42}),
    Case("array_items_integer", "case_10_array_items_integer", '调用 case_10_array_items_integer，value 为 ["42","5"]。', ["42", "5"], [42, 5]),
    Case("array_items_object", "case_11_array_items_object", '调用 case_11_array_items_object，value 为 [{"count":"42"}]。', [{"count": "42"}], [{"count": 42}]),
    Case("number_whole_normalized", "case_12_number_whole_normalized", "调用 case_12_number_whole_normalized，value 为 5.0。", "5.0", 5),
    Case("number_trailing_dot", "case_13_number_trailing_dot", "调用 case_13_number_trailing_dot，value 为 108.。", "108.", 108),
    Case("boolean_with_spaces", "case_14_boolean_with_spaces", "调用 case_14_boolean_with_spaces，value 字符串为 “ true ”，注意保留前后空格。", " true ", True),
    Case("additional_properties_integer", "case_15_additional_properties_integer", '调用 case_15_additional_properties_integer，value 为 {"x":"42"}。', {"x": "42"}, {"x": 42}),
    Case("prefix_items_tuple", "case_16_prefix_items_tuple", '调用 case_16_prefix_items_tuple，value 为 ["1","two",true]。', ["1", "two", True], [1, "two", True]),
    Case("const_string", "case_17_const_string", "调用 case_17_const_string，value 为 abc。", "abc", "abc"),
    Case("anyof_object_properties", "case_18_anyof_object_properties", '调用 case_18_anyof_object_properties，value 为 {"count":"42"}。', {"count": "42"}, {"count": 42}),
    Case("oneof_array_items", "case_19_oneof_array_items", '调用 case_19_oneof_array_items，value 为 ["42","5"]。', ["42", "5"], [42, 5]),
    Case("allof_object_properties", "case_20_allof_object_properties", '调用 case_20_allof_object_properties，value 为 {"count":"42","name":"abc"}。', {"count": "42", "name": "abc"}, {"count": 42, "name": "abc"}),
    Case("allof_integer", "case_21_allof_integer", "调用 case_21_allof_integer，value 为 42。", "42", 42),
    Case("prefix_items_items_non_overlap", "case_22_prefix_items_items_non_overlap", '调用 case_22_prefix_items_items_non_overlap，value 为 ["42","7","8"]。', ["42", "7", "8"], ["42", 7, 8]),
    Case("root_properties_with_anyof", "case_23_root_properties_with_anyof", '请调用 case_23_root_properties_with_anyof，参数 value 是 JSON 对象，只包含 root_count 和 branch_count 两个字段：{"root_count":"1","branch_count":"2"}。不要输出 anyOf 或 properties 字段。', {"root_count": "1", "branch_count": "2"}, {"root_count": 1, "branch_count": 2}),
    Case("null_uppercase", "case_24_null_uppercase", "调用 case_24_null_uppercase，value 为 NULL。", "NULL", None),
    Case("untyped_properties", "case_25_untyped_properties", '调用 case_25_untyped_properties，value 为 {"count":"42"}。', {"count": "42"}, {"count": 42}),
    Case("prefix_items_without_type", "case_26_prefix_items_without_type", '调用 case_26_prefix_items_without_type，value 为 ["42"]。', ["42"], [42]),
    Case("properties_plus_additional", "case_27_properties_plus_additional", '调用 case_27_properties_plus_additional，value 为 {"id":"123","extra":"7"}。', {"id": "123", "extra": "7"}, {"id": "123", "extra": 7}),
    Case("nested_allof_in_property", "case_28_nested_allof_in_property", '调用 case_28_nested_allof_in_property，value 为 {"count":"42","name":"abc"}。', {"count": "42", "name": "abc"}, {"count": 42, "name": "abc"}),
]


def request_once(base_url: str, case: Case, timeout: float, stream: bool = False, model: str = "qwen4-35b-a3b") -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": case.prompt}],
        "max_tokens": 256,
        "temperature": 0,
        "stream": stream,
        "tools": TOOLS,
        "tool_choice": {"type": "function", "function": {"name": case.tool}},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        if not stream:
            return json.load(response)

        argument_parts: list[str] = []
        for raw_line in response:
            if not raw_line.startswith(b"data:"):
                continue
            payload = raw_line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            event = json.loads(payload)
            for choice in event.get("choices") or []:
                for tool_call in (choice.get("delta") or {}).get("tool_calls") or []:
                    arguments = (tool_call.get("function") or {}).get("arguments")
                    if arguments:
                        argument_parts.append(arguments)
        return {"choices": [{"message": {"tool_calls": [{"function": {"arguments": "".join(argument_parts)}}]}}]}


def extract_arguments(data: dict[str, Any]) -> Any:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    if not calls:
        raise AssertionError("no tool call was returned")
    function = calls[0].get("function") or {}
    raw = function.get("arguments")
    return json.loads(raw) if isinstance(raw, str) else raw


def compare(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return type(actual) is type(expected) and actual == expected
    return actual == expected and type(actual) is type(expected)


def run(base_url: str, timeout: float, mode: str, case_filter: str | None = None, model: str = "qwen4-35b-a3b") -> int:
    modes = ["non-stream", "stream"] if mode == "both" else [mode]
    cases = [case for case in CASES if not case_filter or case_filter in case.name]
    if not cases:
        print(f"no cases matched filter: {case_filter}")
        return 1
    passed = 0
    total = 0
    for stream_mode in modes:
        print(f"\n=== MODE: {stream_mode} ===")
        for case in cases:
            total += 1
            try:
                data = request_once(base_url, case, timeout, stream=(stream_mode == "stream"), model=model)
                actual = extract_arguments(data).get("value")
                ok = compare(actual, case.expected)
                print(f"{case.name}: {'PASS' if ok else 'FAIL'}")
                print(f"  expected: {case.expected!r} ({type(case.expected).__name__})")
                print(f"  actual:   {actual!r} ({type(actual).__name__})")
                passed += int(ok)
            except Exception as exc:
                print(f"{case.name}: ERROR")
                print(f"  {exc!r}")
    print(f"\nSUMMARY: {passed}/{total} passed")
    return 0 if passed == total else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1/chat/completions",
        help="pico OpenAI-compatible chat completions endpoint",
    )
    parser.add_argument("--model", default="qwen4-35b-a3b", help="served model alias")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--mode", choices=("non-stream", "stream", "both"), default="both")
    parser.add_argument("--case", help="run only cases whose name contains this substring")
    args = parser.parse_args()
    return run(args.base_url, args.timeout, args.mode, args.case, args.model)


if __name__ == "__main__":
    sys.exit(main())
