"""Local text/image/frame chat, using the same model loaders as zord-serve."""
from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from . import server


_FRAME_EXTENSIONS = frozenset({".avif", ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})
_HELP = "Commands: /image PATH, /video FRAME1,FRAME2,... or DIR, /stats, /reset, /quit"


def _local_path(value: str) -> Path:
    if not value:
        raise ValueError("An attachment path is required")
    return Path(value).expanduser().resolve()


def _attachment(kind: str, argument: str) -> dict:
    # Accept both unquoted spaces and shell-style quotes for paths. Commas
    # separate video frames; a directory is read in lexical filename order.
    words = shlex.split(argument, comments=False)
    if not words:
        raise ValueError(f"Usage: /{kind} {'PATH' if kind == 'image' else 'FRAME1,FRAME2,... or DIR'}")
    value = ' '.join(words)
    path = _local_path(value)
    if kind == "video":
        if path.is_dir():
            frames = sorted(p for p in path.iterdir() if p.suffix.lower() in _FRAME_EXTENSIONS and p.is_file())
        elif path.is_file():
            frames = [path]
        else:
            frames = [_local_path(s.strip()) for s in value.split(',')]
        if not frames or not all(p.is_file() for p in frames):
            raise ValueError("/video requires existing raster frames or a directory containing them")
        return {"type": "video_url", "video_url": {"frames": [str(p) for p in frames]}}
    if not path.is_file():
        raise ValueError("/image requires an existing image file")
    return {"type": "image_url", "image_url": {"url": str(path)}}


@dataclass(frozen=True)
class _Turn:
    tokens: int
    seconds: float
    ttft: float | None
    speculative: dict | None


class ChatSession:
    """One local conversation. Only a successful turn consumes its attachments."""

    def __init__(self, runtime, tokenizer, *, max_tokens=32, thinking=False, decoder=None):
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.decoder = decoder
        self.messages: list[dict] = []
        self.attachments: list[dict] = []
        self.last_turn: _Turn | None = None

    def reset(self):
        self.messages.clear()
        self.attachments.clear()
        self.last_turn = None

    def attach(self, kind: str, argument: str):
        if not callable(getattr(self.runtime, "vision_encoder", None)) or not callable(
            getattr(self.runtime, "prefill_multimodal", None)
        ):
            raise ValueError("This model does not support multimodal chat")
        if kind == "video" and server._is_deepseek(self.runtime):
            raise ValueError("DeepSeek multimodal chat only supports images")
        self.attachments.append(_attachment(kind, argument))

    def turn(self, prompt: str) -> str:
        start = perf_counter()
        content = [*self.attachments, {"type": "text", "text": prompt}] if self.attachments else prompt
        user = {"role": "user", "content": content}
        messages, media = server._normalize_chat_messages([*self.messages, user], allow_local=True)
        sampling = dict(max_new_tokens=self.max_tokens, temperature=0.0, top_p=1.0)
        ids, first = [], None
        use_spec = not media and self.decoder is not None
        with ExitStack() as cleanup:
            if media:
                prompt_ids, vision = server._prepare_multimodal_chat(
                    self.runtime, self.tokenizer, messages, media, self.thinking,
                )
                tokens = cleanup.enter_context(server._generate_multimodal(
                    self.runtime, prompt_ids, vision, **sampling,
                ))
            else:
                formatted = server.format_chat_prompt(messages, tokenizer=self.tokenizer, enable_thinking=self.thinking)
                generator = self.decoder if use_spec else self.runtime
                tokens = generator.generate(self.tokenizer.encode(formatted), **sampling)
                if callable(close := getattr(tokens, "close", None)):
                    cleanup.callback(close)
            for token in tokens:
                if token == self.runtime.eos_token_id:
                    break
                if first is None:
                    first = perf_counter() - start
                ids.append(int(token))
        # Decode the entire sequence to preserve Unicode and tokenizer boundaries.
        text = self.tokenizer.decode(ids)
        speculative = self.decoder.stats.to_dict() if use_spec else None
        self.last_turn = _Turn(len(ids), perf_counter() - start, first, speculative)
        self.messages.extend((user, {"role": "assistant", "content": text}))
        self.attachments.clear()
        return text

    def stats(self) -> str:
        m = self.runtime.get_metrics()
        turn = self.last_turn
        if turn is None:
            timings = "no generation yet | tok/s: n/a | TTFT: n/a"
        else:
            ttft = "n/a" if turn.ttft is None else f"{turn.ttft * 1000:.1f} ms"
            timings = f"{turn.tokens} tokens | {turn.tokens / max(turn.seconds, 1e-9):.2f} tok/s | TTFT: {ttft}"
        kv = m.get("kv_cache", {})
        ratio = kv.get("compression_ratio") if turn is not None else None
        compression = "n/a" if ratio is None else f"{ratio:.2f}x"
        spec = turn.speculative if turn is not None else None
        acceptance = ("n/a" if not spec or not spec["speculative_drafted"] else
                      f"{spec['acceptance_rate']:.1%} ({spec['speculative_accepted']}/{spec['speculative_drafted']})")
        rss = m.get("ram_rss_mb")
        memory = "n/a" if rss is None else f"{rss:.1f} MiB"
        return f"{timings} | KV compression: {compression} | Speculative acceptance: {acceptance} | Peak RSS: {memory}"


def _repl(session: ChatSession, stdin, stdout, stderr) -> None:
    interactive = stdin.isatty()
    if interactive:
        print(_HELP, file=stderr)
    while True:
        if interactive:
            print("you> ", end="", file=stderr, flush=True)
        line = stdin.readline()
        if not line:
            return
        text = line.strip()
        if not text:
            continue
        try:
            if not text.startswith('/'):
                print(session.turn(text), file=stdout, flush=True)
                continue
            command, *args = text.split(maxsplit=1)
            if command in ("/image", "/video"):
                session.attach(command[1:], args[0] if args else "")
                print(f"{command[1:].capitalize()} attached to the next prompt.", file=stderr)
            elif args:
                raise ValueError(f"Unexpected arguments to {command}. {_HELP}")
            elif command == "/quit":
                return
            elif command == "/reset":
                session.reset()
                print("Conversation reset.", file=stdout, flush=True)
            elif command == "/stats":
                print(session.stats(), file=stdout, flush=True)
            else:
                raise ValueError(f"Unknown command {command}. {_HELP}")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"zord-chat: {exc}", file=stderr, flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="zord-chat", description="Local interactive multimodal zord-engine chat")
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--megazord-dir", help="Hadamard-GPTQ Megazord export")
    model.add_argument("--qwen4-exl3-dir", help="Qwen4 EXL3 export")
    model.add_argument("--deepseek-exl3-dir", help="DeepSeek EXL3 export")
    model.add_argument("--synthetic", action="store_true", help="Tiny Qwen4 smoke-test model")
    model.add_argument("--synthetic-deepseek", action="store_true", help="Tiny DeepSeek smoke-test model")
    p.add_argument("--vision-model-dir", help="Separate vision export (DeepSeek or vulkan-native)")
    p.add_argument("--hple", help="Packed PLE/Engram table")
    p.add_argument("--dense-bits", type=int, choices=(4, 6, 8), help="Affine quantization for Qwen4 dense weights")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable the tokenizer's thinking template")
    p.add_argument("--prompt", help="Generate one response and exit")
    p.add_argument("--max-tokens", type=server._positive_int, default=32, help="Maximum new tokens per turn")
    server._add_backend_argument(p)
    server._add_context_arguments(p)
    server._add_speculative_arguments(p, bare_flag=True)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    server._validate_cli_backend(parser, args)
    synthetic = args.synthetic or args.synthetic_deepseek
    qwen_export = args.megazord_dir or args.qwen4_exl3_dir
    if args.dense_bits is not None and not qwen_export:
        parser.error("--dense-bits requires --megazord-dir or --qwen4-exl3-dir")
    if args.hple is not None and synthetic:
        parser.error("--hple requires an exported checkpoint")
    if args.vision_model_dir and args.backend != "vulkan-native" and not args.deepseek_exl3_dir:
        parser.error("--vision-model-dir requires --deepseek-exl3-dir or --backend vulkan-native")
    if (args.backend != "vulkan-native" and args.deepseek_exl3_dir
            and args.speculative in ("mtp", "dspark", "cascade") and not args.dspark_weights):
        parser.error(f"--speculative {args.speculative} requires --dspark-weights for DeepSeek exports")
    try:
        with ExitStack() as cleanup:
            scratch = (cleanup.enter_context(tempfile.TemporaryDirectory(prefix="zord_chat_"))
                       if synthetic and args.backend != "vulkan-native" else None)
            rt, tokenizer_dir = server._load_cli_runtime(parser, args, synthetic_dir=scratch)
            cleanup.callback(rt.close)
            tok = server.load_hf_tokenizer(tokenizer_dir) if tokenizer_dir else server.SimpleByteTokenizer(rt.vocab_size)
            decoder = server._make_speculative_decoder(
                rt, args.speculative, num_tokens=args.speculative_tokens, model_dir=tokenizer_dir,
                dense_bits=args.dense_bits, synthetic=synthetic, adaptive_k=args.adaptive_k,
                batched_verify=not args.speculative_strict_single_token,
                min_primary_tokens=args.cascade_min_primary_tokens, dspark_weights=args.dspark_weights,
            )
            chat = ChatSession(rt, tok, max_tokens=args.max_tokens, thinking=args.thinking, decoder=decoder)
            if args.prompt is None:
                _repl(chat, sys.stdin, sys.stdout, sys.stderr)
            else:
                print(chat.turn(args.prompt))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"zord-chat: {exc}\n")


if __name__ == "__main__":
    main()
