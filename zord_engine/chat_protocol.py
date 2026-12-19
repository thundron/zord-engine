"""OpenAI chat request policy and Qwen4/DeepSeek structured-output codecs."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Iterator

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON object key")
        obj[key] = value
    return obj


def _bad_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


_JSON = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_bad_constant)


def _wire(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _prompt_json(value):
    # Keep literal delimiters in descriptions/values out of flat prompt encoders.
    return _wire(value).replace("<", r"\u003c").replace(">", r"\u003e")


def _call_parts(call: Any) -> tuple[str, dict[str, Any]]:
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        raise ValueError("A tool call must be a function object")
    fn = call.get("function", call)
    if not isinstance(fn, dict):
        raise ValueError("A tool call requires a function object")
    name, args = fn.get("name"), fn.get("arguments")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Invalid tool call function name")
    if isinstance(args, str):
        args = _JSON.decode(args.strip())
    if not isinstance(args, dict):
        raise ValueError("Tool call arguments must be a JSON object")
    _wire(args)  # Reject non-finite numbers, including overflowing JSON exponents.
    return name, args


def normalize_tool_history(messages: list[dict[str, Any]]) -> bool:
    """Prepare native-template history and check links to the assistant turn."""
    pending: set[str] = set()
    has_history = False
    for msg in messages:
        role, calls = msg["role"], msg.get("tool_calls")
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if (calls is not None or not isinstance(msg["content"], str)
                    or not isinstance(call_id, str) or call_id not in pending):
                raise ValueError("A tool message requires text and a matching pending tool_call_id")
            pending.remove(call_id)
            continue
        if pending:
            raise ValueError("Each assistant tool call must have a following tool result")
        if calls is None:
            continue
        if role != "assistant" or not isinstance(calls, list):
            raise ValueError("Only assistant messages may have a tool_calls array")
        normalized = []
        for call in calls:
            if (not isinstance(call, dict) or call.get("type") != "function"
                    or not isinstance(call.get("function"), dict)):
                raise ValueError("Invalid assistant tool_calls entry")
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id or call_id in pending:
                raise ValueError("Assistant tool call IDs must be nonempty and unique in the turn")
            name, args = _call_parts(call)
            pending.add(call_id)
            normalized.append({"id": call_id, "type": "function",
                               "function": {"name": name, "arguments": args}})
        msg["tool_calls"] = normalized
        has_history |= bool(normalized)
    if pending:
        raise ValueError("Each assistant tool call must have a following tool result")
    return has_history


@dataclass(frozen=True)
class OutputSpec:
    tools: dict[str, dict[str, Any]]
    choice: str
    guard_calls: bool
    json_object: bool
    parallel: bool

    @property
    def structured(self) -> bool:
        return self.guard_calls or self.json_object

    @classmethod
    def from_request(cls, req: dict[str, Any], has_history: bool) -> OutputSpec:
        tools = req.get("tools")
        if tools is None:
            tools = []
        if not isinstance(tools, list):
            raise ValueError("`tools` must be an array of function tools")
        offered = {}
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError("Only tools of type `function` are supported")
            fn = tool.get("function")
            if not isinstance(fn, dict):
                raise ValueError("Each tool requires a `function` object")
            name = fn.get("name")
            if not isinstance(name, str) or not _NAME.fullmatch(name) or name in offered:
                raise ValueError("Tool names must be unique and match [A-Za-z0-9_-]{1,64}")
            description = fn.get("description")
            if "description" in fn and not isinstance(description, str):
                raise ValueError("Tool descriptions must be strings")
            params = fn.get("parameters", {"type": "object", "properties": {}})
            if (not isinstance(params, dict) or params.get("type", "object") != "object"
                    or ("properties" in params and not isinstance(params["properties"], dict))):
                raise ValueError("Tool parameters must be an object schema")
            strict = fn.get("strict")
            if strict is not None and not isinstance(strict, bool):
                raise ValueError("`function.strict` must be a boolean")
            if strict:
                raise ValueError("`function.strict: true` is not supported")
            schema = {"name": name, "parameters": params}
            if description is not None:
                schema["description"] = description
            _wire(schema)
            offered[name] = schema

        raw_choice = req.get("tool_choice")
        active = offered
        if raw_choice is None:
            choice = "auto" if offered else "none"
        elif isinstance(raw_choice, str) and raw_choice in ("auto", "none", "required"):
            choice = raw_choice
        elif isinstance(raw_choice, dict) and raw_choice.get("type") == "function":
            fn = raw_choice.get("function")
            name = fn.get("name") if isinstance(fn, dict) else None
            if not isinstance(name, str) or name not in offered:
                raise ValueError("Named `tool_choice` must refer to a declared tool")
            active, choice = {name: offered[name]}, "named"
        else:
            raise ValueError("Invalid `tool_choice`; expected auto, none, required, or a named function")
        if choice == "required" and not offered:
            raise ValueError("`tool_choice: required` needs at least one tool")
        if choice == "none" or not offered:
            active, choice = {}, "none"

        parallel = req.get("parallel_tool_calls", True)
        if not isinstance(parallel, bool):
            raise ValueError("`parallel_tool_calls` must be a boolean")
        fmt = req.get("response_format")
        if fmt is not None and (not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_object")):
            raise ValueError("`response_format.type` must be `text` or `json_object`")
        return cls(active, choice, bool(offered or has_history or raw_choice is not None),
                   fmt is not None and fmt["type"] == "json_object", parallel)

    def prepare_prompt(self, messages: list[dict[str, Any]], *, deepseek: bool) -> list[dict[str, Any]]:
        if not self.structured:
            return messages
        rules = []
        if self.tools:
            definitions = [{"type": "function", "function": fn} for fn in self.tools.values()]
            rules.append("Available function definitions (JSON):\n" + _prompt_json(definitions))
            if self.choice == "named":
                rules.append(f"Call {next(iter(self.tools))} exactly once in this turn.")
            elif self.choice == "required":
                rules.append("Call at least one of the listed functions in this turn.")
            else:
                rules.append("Call a listed function only when useful; otherwise answer normally.")
            if not self.parallel:
                rules.append("Do not emit more than one tool call.")
            if deepseek:
                rules.append(
                    'Emit tool calls as <｜DSML｜ calls> containing '
                    '<｜DSML｜ invoke name="FUNCTION"><｜DSML｜ parameter name="KEY" string="true">'
                    'VALUE</｜DSML｜ parameter></｜DSML｜ invoke>, then </｜DSML｜ calls>. '
                    'Use string="false" for JSON values. Alternatively output only '
                    '{"tool_calls":[{"name":"FUNCTION","arguments":{}}]}.'
                )
            else:
                rules.append('Emit each call as <tool_call>{"name":"FUNCTION","arguments":{}}</tool_call>.')
        elif self.guard_calls:
            rules.append("Do not emit any tool calls in this turn.")
        if self.json_object:
            rules.append("When not calling a tool, output exactly one valid JSON object, without prose or code fences.")
        instructions = "\n\n".join(rules)
        result = [{k: v for k, v in msg.items() if k not in ("tools", "response_format")} for msg in messages]
        if result[0]["role"] != "system":
            result.insert(0, {"role": "system", "content": instructions})
        else:
            content = result[0]["content"]
            if isinstance(content, list):
                result[0]["content"] = [*content, {"type": "text", "text": "\n\n" + instructions}]
            else:
                result[0]["content"] = f"{content}\n\n{instructions}" if content else instructions
        return result


def chatml_history_content(msg: dict[str, Any]) -> Any:
    """Retain call/result links when there is no native chat template."""
    content = msg.get("content", "")
    if msg.get("role") == "tool" and msg.get("tool_call_id"):
        return _prompt_json({"tool_call_id": msg["tool_call_id"], "content": content})
    if msg.get("role") == "assistant" and msg.get("tool_calls"):
        calls = "\n".join("<tool_call>" + _prompt_json({"id": call["id"], **call["function"]}) + "</tool_call>"
                          for call in msg["tool_calls"])
        if isinstance(content, list):
            return [*content, {"type": "text", "text": "\n" + calls}]
        return ((content + "\n") if content else "") + calls
    return content


_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.S | re.I)
_QWEN_OPEN, _QWEN_CLOSE = "<tool_call>", "</tool_call>"
_DS_OPEN, _DS_CLOSE = "<｜DSML｜ calls>", "</｜DSML｜ calls>"
_DS_CALLS_OPEN, _DS_CALLS_CLOSE = "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"
_DS_CALL_OPEN, _DS_CALL_CLOSE = "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"
_MARKER = re.compile(r"</?tool_call(?=[>\s]|$)|</?｜DSML｜(?=[>\s]|$)|<｜tool▁calls?▁(?:begin|end)｜>")
_QWEN_FN = re.compile(r"\s*<function=([^>\r\n]+)>\s*(.*?)</function>\s*", re.S)
_QWEN_PARAM = re.compile(r"<parameter=([^>\r\n]+)>\r?\n?(.*?)\r?\n?</parameter>", re.S)
_DS_INVOKE = re.compile(r'<｜DSML｜ invoke name="([^"\r\n]+)">(.*?)</｜DSML｜ invoke>', re.S)
_DS_PARAM = re.compile(r'<｜DSML｜ parameter name="([^"\r\n]+)" string="(true|false)">(.*?)</｜DSML｜ parameter>', re.S)
_DS_LEGACY_FN = re.compile(r"function<｜tool▁sep｜>([^\r\n]+)\r?\n(.*)", re.S)


def _json_body(text):
    text = text.strip()
    fence = _FENCE.fullmatch(text)
    return fence[1].strip() if fence else text


def _matches(pattern: re.Pattern[str], text: str) -> Iterator[re.Match[str]]:
    pos = 0
    for match in pattern.finditer(text):
        if text[pos:match.start()].strip():
            raise ValueError("Unexpected text inside tool call block")
        yield match
        pos = match.end()
    if text[pos:].strip():
        raise ValueError("Incomplete tool call block")


def _close_block(text, pos, close):
    end = text.find(close, pos)
    if end == -1:
        raise ValueError("Missing tool call closing delimiter")
    return text[pos:end], end + len(close)


def _json_call_block(text, pos, close):
    start = len(text) - len(text[pos:].lstrip())
    call, end = _JSON.raw_decode(text, start)
    rest = text[end:].lstrip()
    if not rest.startswith(close):
        raise ValueError("Expected closing delimiter after tool call JSON")
    return _call_parts(call), len(text) - len(rest) + len(close)


def _qwen_native(body, spec):
    match = _QWEN_FN.fullmatch(body)
    if not match:
        raise ValueError("Malformed Qwen4 function block")
    name, body = match.groups()
    props = spec.tools.get(name, {}).get("parameters", {}).get("properties", {})
    args = {}
    for key, value in (m.groups() for m in _matches(_QWEN_PARAM, body)):
        if key in args:
            raise ValueError("Duplicate tool parameter")
        schema = props.get(key)
        if not isinstance(schema, dict) or schema.get("type") != "string":
            try:
                value = _JSON.decode(value.strip())
            except ValueError:
                pass
        args[key] = value
    return _call_parts({"name": name, "arguments": args})


def _deepseek_native(body):
    calls = []
    for invoke in _matches(_DS_INVOKE, body):
        args = {}
        for key, is_string, value in (m.groups() for m in _matches(_DS_PARAM, invoke[2])):
            if key in args:
                raise ValueError("Duplicate tool parameter")
            args[key] = value if is_string == "true" else _JSON.decode(value.strip())
        calls.append(_call_parts({"name": invoke[1], "arguments": args}))
    if not calls:
        raise ValueError("Empty DeepSeek calls block")
    return calls


def _deepseek_legacy_call(text, pos):
    start = pos + len(_DS_CALL_OPEN)
    if text[start:].lstrip().startswith("{"):
        return _json_call_block(text, start, _DS_CALL_CLOSE)
    body, end = _close_block(text, start, _DS_CALL_CLOSE)
    match = _DS_LEGACY_FN.fullmatch(body.strip())
    if match:
        return _call_parts({"name": match[1].strip(), "arguments": _json_body(match[2])}), end
    return _call_parts(_JSON.decode(_json_body(body))), end


def _split_calls(text, spec):
    content, calls = [], []
    pos = 0
    while marker := _MARKER.search(text, pos):
        start = marker.start()
        content.append(text[pos:start])
        if text.startswith(_QWEN_OPEN, start):
            after_open = start + len(_QWEN_OPEN)
            # Decode JSON before looking for the closing tag (it can appear in strings).
            if text[after_open:].lstrip().startswith("{"):
                call, pos = _json_call_block(text, after_open, _QWEN_CLOSE)
            else:
                body, pos = _close_block(text, after_open, _QWEN_CLOSE)
                call = _qwen_native(body, spec)
            calls.append(call)
        elif text.startswith(_DS_OPEN, start):
            body, pos = _close_block(text, start + len(_DS_OPEN), _DS_CLOSE)
            calls.extend(_deepseek_native(body))
        elif text.startswith(_DS_CALL_OPEN, start):
            call, pos = _deepseek_legacy_call(text, start)
            calls.append(call)
        elif text.startswith(_DS_CALLS_OPEN, start):
            pos = start + len(_DS_CALLS_OPEN)
            before = len(calls)
            while True:
                pos = len(text) - len(text[pos:].lstrip())
                if text.startswith(_DS_CALLS_CLOSE, pos) and len(calls) > before:
                    pos += len(_DS_CALLS_CLOSE)
                    break
                if not text.startswith(_DS_CALL_OPEN, pos):
                    raise ValueError("Malformed DeepSeek calls block")
                call, pos = _deepseek_legacy_call(text, pos)
                calls.append(call)
        else:
            raise ValueError("Unexpected tool call delimiter")
    content.append(text[pos:])
    return "".join(content).strip(), calls


def finish_structured_chat(
    text: str, finish_reason: str, spec: OutputSpec, *, deepseek: bool, enable_thinking: bool,
) -> tuple[dict[str, Any], str]:
    text = text.lstrip()
    if text.startswith("<think>"):
        _, boundary, text = text.partition("</think>")
        if not boundary:
            raise ValueError("Incomplete reasoning block")
    elif enable_thinking and not text.startswith(("{", "```", _QWEN_OPEN, _DS_OPEN, _DS_CALLS_OPEN, _DS_CALL_OPEN)):
        # Some templates prefill only the opening reasoning tag.
        _, boundary, answer = text.partition("</think>")
        if boundary:
            text = answer
    text = text.removeprefix("</think>").strip()
    body = _json_body(text)
    try:
        obj = _JSON.decode(body)
    except ValueError:
        obj = None
        is_json = False
    else:
        is_json = True

    calls = []
    if spec.guard_calls and isinstance(obj, dict) and set(obj) == {"tool_calls"}:
        items = obj["tool_calls"]
        # In JSON mode, ordinary JSON objects are still valid when no tool is
        # active. Otherwise the dedicated envelope is reserved for tool calls.
        if spec.tools or not spec.json_object:
            if not isinstance(items, list) or not items:
                raise ValueError("JSON tool fallback needs a nonempty tool_calls array")
            calls, text = [_call_parts(item) for item in items], ""
    elif (deepseek and spec.guard_calls and not spec.json_object and isinstance(obj, dict)
          and (set(obj) in ({"name", "arguments"}, {"type", "function"}, {"type", "name", "arguments"}))):
        calls, text = [_call_parts(obj)], ""
    elif not is_json and spec.guard_calls:
        if re.match(r'\{\s*"tool_calls"\s*:', body):
            raise ValueError("Malformed JSON tool fallback")
        text, calls = _split_calls(text, spec)

    if calls and spec.choice != "none":
        if any(name not in spec.tools for name, _ in calls):
            raise ValueError("Model called an unavailable function")
        if len(calls) > 1 and (spec.choice == "named" or not spec.parallel):
            raise ValueError("Model emitted more than one tool call")
        return {
            "role": "assistant",
            "content": None if spec.json_object else (text or None),
            "tool_calls": [
                {"id": "call_" + uuid.uuid4().hex, "type": "function",
                 "function": {"name": name, "arguments": _wire(args)}} for name, args in calls
            ],
        }, "tool_calls"
    if spec.choice in ("required", "named"):
        raise ValueError("Model did not emit the required tool call")
    if spec.json_object:
        if calls:  # Call suppression may have left a JSON answer after the markup.
            body = _json_body(text)
            obj = _JSON.decode(body)
        if not isinstance(obj, dict):
            raise ValueError("Model did not emit exactly one valid JSON object")
        _wire(obj)
        text = body
    return {"role": "assistant", "content": text}, finish_reason
