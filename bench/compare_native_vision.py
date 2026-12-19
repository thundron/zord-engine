#!/usr/bin/env python3
"""External v1.20.0 reference check. Not imported by the native binary."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from zord_engine.qwen4_loader import load_qwen4_exl3_runtime
from zord_engine.qwen4_vision import (
    load_qwen4_vision_encoder,
    preprocess_image,
    preprocess_video_frames,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("hple", type=Path)
    p.add_argument("tokenizer", type=Path)
    args = p.parse_args()
    binary = str(args.binary.resolve())
    prompt = "What is shown?\n"
    text = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json")).encode(prompt).ids
    encoder = load_qwen4_vision_encoder(args.model, backend="numpy")
    rt = load_qwen4_exl3_runtime(args.model, ple_hple_path=args.hple, backend="metal", load_vision=False)
    try:
        rt.vision_encoder = encoder
        with tempfile.TemporaryDirectory(prefix="zord-vision-check-") as temp:
            work = Path(temp)
            coords = np.arange(224, dtype=np.uint16)
            x, y = np.meshgrid(coords, coords)
            frames, paths = [], []
            for i in range(3):
                pixels = np.stack((x + 32 * i, y + 16 * i, (x ^ y) * 3 + 8 * i), axis=-1).astype(np.uint8)
                frames.append(Image.fromarray(pixels))
                path = work / f"frame{i}.ppm"
                path.write_bytes(b"P6\n224 224\n255\n" + pixels.tobytes())
                paths.append(str(path))
            for kind in ("image", "video"):
                cfg = encoder.config
                if kind == "image":
                    patches, grid = preprocess_image(frames[0], config=cfg)
                    kwargs = dict(pixel_values=patches, image_grid_thw=grid)
                    pid = rt.cfg.image_token_id
                    attachment = paths[0]
                else:
                    patches, grid = preprocess_video_frames(frames, config=cfg)
                    kwargs = dict(pixel_values_videos=patches, video_grid_thw=grid)
                    pid = rt.cfg.video_token_id
                    attachment = ",".join(paths)
                expected = encoder(patches, grid)
                feature_path = work / f"{kind}.safetensors"
                common = ["--model", str(args.model), "--" + kind, attachment]
                subprocess.run([binary, "vision", *common, "--output", str(feature_path)], check=True, stdout=subprocess.DEVNULL)
                actual = load_file(feature_path)["features"]
                if actual.shape != expected.shape:
                    raise AssertionError((actual.shape, expected.shape))
                error = float(np.max(np.abs(actual - expected)))
                if not error <= 1e-4:
                    raise AssertionError((kind, error))

                expanded = [rt.cfg.vision_start_token_id, *([pid] * len(expected)), rt.cfg.vision_end_token_id, *text]
                state = rt.new_state()
                logits = rt.prefill_multimodal(expanded, state, **kwargs)
                oracle = []
                for i in range(8):
                    token = int(np.argmax(logits))
                    oracle.append(token)
                    if i < 7:
                        logits = rt.decode_token(token, state)
                ids = json.loads(subprocess.check_output([binary, "run", *common, "--hple", str(args.hple),
                    "--tokenizer", str(args.tokenizer), "--prompt", prompt, "--max-tokens", "8", "--print-ids", "--ignore-eos"]))
                print(json.dumps({"type": kind, "grid": grid.tolist(), "feature_shape": actual.shape,
                    "max_abs_error": error, "reference_ids": oracle, "native_ids": ids,
                    "matching_ids": sum(x == y for x, y in zip(oracle, ids))}), flush=True)
    finally:
        rt.close()


if __name__ == "__main__":
    main()
