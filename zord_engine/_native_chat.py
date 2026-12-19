"""Anthropic Messages and OpenAI Responses wire adapters for the chat engine."""
from __future__ import annotations

import json
import math
import time
import uuid


def _text(block):
    if not isinstance(block, dict) or not isinstance(block.get("text"), str):
        raise ValueError("A text block requires a text string")
    return {"type": "text", "text": block["text"]}


def _image(block):
    source = block.get("source")
    if not isinstance(source, dict) or source.get("type") != "base64":
        raise ValueError("Images require a base64 source; remote URLs are not supported")
    media_type, data = source.get("media_type"), source.get("data")
    if media_type not in ("image/jpeg", "image/png", "image/gif", "image/webp") or not isinstance(data, str):
        raise ValueError("Invalid image media_type or data")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}


def _options(req, *, limit_key, default_max, max_temperature):
    limit = req.get(limit_key, default_max)
    if type(limit) is not int or limit <= 0:
        raise ValueError(f"`{limit_key}` must be a positive integer")
    stream = req.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("`stream` must be a boolean")
    model = req.get("model")
    if model is not None and (not isinstance(model, str) or not model):
        raise ValueError("`model` must be a non-empty string")
    temperature, top_p = req.get("temperature", 0.0), req.get("top_p", 1.0)
    for key, value, upper in (("temperature", temperature, max_temperature), ("top_p", top_p, 1)):
        if type(value) not in (int, float) or not 0 <= value <= upper or not math.isfinite(value):
            raise ValueError(f"`{key}` must be a finite number between 0 and {upper}")
    return dict(model=model, stream=stream, max_tokens=limit, temperature=temperature, top_p=top_p)


def anthropic_request(req):
    chat = _options(req, limit_key="max_tokens", default_max=256, max_temperature=1)
    messages = []
    system = req.get("system")
    if system is not None:
        if isinstance(system, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in system):
            system = "\n".join(_text(b)["text"] for b in system)
        if not isinstance(system, str):
            raise ValueError("`system` must be a string or a list of text blocks")
        if system:
            messages.append({"role": "system", "content": system})

    incoming = req.get("messages")
    if not isinstance(incoming, list) or not incoming:
        raise ValueError("`messages` must be a non-empty list")
    for item in incoming:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise ValueError("Each message requires a user or assistant role")
        role, content = item["role"], item.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list) or not content:
            raise ValueError("Message content must be a string or a non-empty block list")
        parts, calls, result_images = [], [], []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError("Each content block must be an object")
            kind = block.get("type")
            if kind == "text":
                parts.append(_text(block))
            elif kind == "image" and role == "user":
                parts.append(_image(block))
            elif kind == "tool_use" and role == "assistant":
                args = block.get("input")
                if not isinstance(args, dict):
                    raise ValueError("`tool_use.input` must be an object")
                calls.append({"id": block.get("id"), "type": "function",
                              "function": {"name": block.get("name"), "arguments": args}})
            elif kind == "tool_result" and role == "user":
                if parts:
                    raise ValueError("Tool results must precede other content in a user message")
                value = block.get("content", "")
                if isinstance(value, list):
                    texts = []
                    for part in value:
                        if not isinstance(part, dict):
                            raise ValueError("Each tool result block must be an object")
                        if part.get("type") == "text":
                            texts.append(_text(part)["text"])
                        elif part.get("type") == "image":
                            result_images.append(_image(part))
                        else:
                            raise ValueError("Tool result blocks support text and base64 images only")
                    value = "\n".join(texts)
                if not isinstance(value, str):
                    raise ValueError("A tool result requires string or block content")
                is_error = block.get("is_error", False)
                if not isinstance(is_error, bool):
                    raise ValueError("`tool_result.is_error` must be a boolean")
                messages.append({"role": "tool", "tool_call_id": block.get("tool_use_id"),
                                 "content": f"Tool execution failed: {value}" if is_error else value})
            else:
                raise ValueError(f"Unsupported {role} content block type: {kind!r}")
        if parts or result_images or calls:
            message = {"role": role, "content": result_images + parts}
            if calls:
                message["tool_calls"] = calls
            messages.append(message)
    chat["messages"] = messages

    tools = req.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("`tools` must be an array")
    chat["tools"] = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type", "custom") != "custom":
            raise ValueError("Only custom function tools are supported")
        if not isinstance(tool.get("input_schema"), dict):
            raise ValueError("A tool requires an `input_schema` object")
        fn = {"name": tool.get("name"), "parameters": tool["input_schema"]}
        if "description" in tool:
            fn["description"] = tool["description"]
        chat["tools"].append({"type": "function", "function": fn})
    choice = req.get("tool_choice")
    if choice is not None:
        if not isinstance(choice, dict):
            raise ValueError("`tool_choice` must be an object")
        kind = choice.get("type")
        if kind == "tool":
            chat["tool_choice"] = {"type": "function", "function": {"name": choice.get("name")}}
        elif kind in ("auto", "none", "any"):
            chat["tool_choice"] = "required" if kind == "any" else kind
        else:
            raise ValueError("Invalid tool_choice type")
        disable_parallel = choice.get("disable_parallel_tool_use", False)
        if not isinstance(disable_parallel, bool):
            raise ValueError("`disable_parallel_tool_use` must be a boolean")
        chat["parallel_tool_calls"] = not disable_parallel
    if req.get("stop_sequences"):
        raise ValueError("Custom stop sequences are not supported")
    if req.get("thinking") is not None and req["thinking"] != {"type": "disabled"}:
        raise ValueError("Extended thinking is not supported on this endpoint")
    return chat


def responses_request(req):
    chat = _options(req, limit_key="max_output_tokens", default_max=32, max_temperature=2)
    if req.get("previous_response_id") is not None or (req.get("store") is not None and req["store"] is not False):
        raise ValueError("Responses are stateless; replay the conversation in `input`")
    metadata = req.get("metadata")
    if metadata is not None and (not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values())):
        raise ValueError("`metadata` must be an object with string values")
    if req.get("tools"):
        raise ValueError("Tools are not supported on this endpoint")
    items = req.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list) or not items:
        raise ValueError("`input` must be a string or a non-empty array of messages")
    instructions = req.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise ValueError("`instructions` must be a string")
    messages = [{"role": "system", "content": instructions}] if instructions else []
    for msg in items:
        if (not isinstance(msg, dict) or msg.get("type", "message") != "message"
                or msg.get("role") not in ("user", "assistant", "system", "developer")):
            raise ValueError("Each input message requires a supported role and message type")
        content = msg.get("content")
        if isinstance(content, list):
            if not all(isinstance(part, dict) and part.get("type") in ("input_text", "output_text")
                       for part in content):
                raise ValueError("Only input_text and output_text content blocks are supported")
            content = [_text(part) for part in content]
        if not isinstance(content, (str, list)):
            raise ValueError("Input message content must be a string or an array of text blocks")
        messages.append({"role": "system" if msg["role"] == "developer" else msg["role"], "content": content})
    chat["messages"] = messages
    return chat


class AnthropicMessage:
    def __init__(self, model, input_tokens):
        self.base = dict(id="msg_" + uuid.uuid4().hex, type="message", role="assistant", model=model,
                         content=[], stop_reason=None, stop_sequence=None,
                         usage=dict(input_tokens=input_tokens, output_tokens=0))

    def result(self, text, calls, finish, output_tokens):
        content = [{"type": "text", "text": text}] if text or not calls else []
        for call in calls:
            function = call["function"]
            content.append({"type": "tool_use", "id": "toolu_" + call["id"].removeprefix("call_"),
                            "name": function["name"], "input": json.loads(function["arguments"])})
        reason = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}[finish]
        return dict(self.base, content=content, stop_reason=reason,
                    usage=dict(self.base["usage"], output_tokens=output_tokens))

    @staticmethod
    def event(kind, **fields):
        return {"type": kind, **fields}

    def begin(self, *, text_block):
        yield self.event("message_start", message=self.base)
        if text_block:
            yield self.event("content_block_start", index=0, content_block={"type": "text", "text": ""})

    def delta(self, piece):
        return self.event("content_block_delta", index=0, delta={"type": "text_delta", "text": piece})

    def error(self, message):
        return self.event("error", error={"type": "api_error", "message": message})

    def end(self, result, *, text_block):
        if text_block:
            yield self.event("content_block_stop", index=0)
        for i, block in enumerate(result["content"][(1 if text_block else 0):], start=int(text_block)):
            yield self.event("content_block_start", index=i, content_block=dict(block, input={}))
            yield self.event("content_block_delta", index=i, delta={
                "type": "input_json_delta", "partial_json": json.dumps(block["input"], ensure_ascii=True),
            })
            yield self.event("content_block_stop", index=i)
        yield self.event("message_delta", delta={"stop_reason": result["stop_reason"], "stop_sequence": None},
                         usage={"output_tokens": result["usage"]["output_tokens"]})
        yield self.event("message_stop")


class OpenAIResponse:
    def __init__(self, model, input_tokens, req):
        self.input_tokens = input_tokens
        self.sequence = 0
        self.base = dict(id="resp_" + uuid.uuid4().hex, object="response", created_at=int(time.time()),
                         model=model, status="in_progress", output=[], error=None, incomplete_details=None,
                         instructions=req.get("instructions"), max_output_tokens=req.get("max_output_tokens"),
                         metadata=req.get("metadata") or {}, parallel_tool_calls=False, previous_response_id=None,
                         store=False, temperature=req.get("temperature", 0.0), top_p=req.get("top_p", 1.0),
                         text={"format": {"type": "text"}}, tool_choice="none", tools=[], truncation="disabled",
                         usage=None)
        self.item = dict(type="message", id="msg_" + uuid.uuid4().hex, role="assistant", status="in_progress",
                         content=[])

    @staticmethod
    def text_part(text):
        return {"type": "output_text", "text": text, "annotations": []}

    def result(self, text, calls, finish, output_tokens):
        status = "incomplete" if finish == "length" else "completed"
        return dict(self.base, status=status,
                    incomplete_details={"reason": "max_output_tokens"} if status == "incomplete" else None,
                    output=[dict(self.item, status=status, content=[self.text_part(text)])],
                    usage={"input_tokens": self.input_tokens, "output_tokens": output_tokens,
                           "total_tokens": self.input_tokens + output_tokens,
                           "input_tokens_details": {"cached_tokens": 0},
                           "output_tokens_details": {"reasoning_tokens": 0}})

    def event(self, kind, **fields):
        sequence = self.sequence
        self.sequence += 1
        return {"type": "response." + kind, "sequence_number": sequence, **fields}

    def begin(self, *, text_block):
        yield self.event("created", response=self.base)
        yield self.event("in_progress", response=self.base)
        yield self.event("output_item.added", output_index=0, item=self.item)
        yield self.event("content_part.added", output_index=0, item_id=self.item["id"], content_index=0,
                         part=self.text_part(""))

    def delta(self, piece):
        return self.event("output_text.delta", output_index=0, item_id=self.item["id"], content_index=0,
                          delta=piece, logprobs=[])

    def error(self, message):
        return dict(self.event("error", code="server_error", message=message, param=None), type="error")

    def end(self, result, *, text_block):
        item, = result["output"]
        part, = item["content"]
        where = dict(output_index=0, item_id=item["id"], content_index=0)
        yield self.event("output_text.done", **where, text=part["text"], logprobs=[])
        yield self.event("content_part.done", **where, part=part)
        yield self.event("output_item.done", output_index=0, item=item)
        yield self.event(result["status"], response=result)
