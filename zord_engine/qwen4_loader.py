"""Real-weight packer & loader for `Qwen/Qwen4-35B-A3B` in `zord_engine`.

Capabilities:
  1. `pack_qwen4_ple_hple`: GPU-accelerated (MLX Metal) streaming packer that compresses the
     40.96 GB BF16 Layer-1 PLE table (`128` sharded tensors, `160M x 128` dims) into a single
     `.hple` binary file (`~7.2 GB` at 2.5 bpw, `~5.5 GB` at 2.0 bpw) with O(chunk) RAM.
  2. `pack_qwen4_zmoe_slabs`: Packs all 40 layers of Qwen4 routed experts (`256` experts/layer)
     into page-aligned `.zmoe` binary slabs for lock-free POSIX `os.pread` streaming.
  3. `SafetensorsPLEAdapter`: Optional 0-RAM bit-exact BF16 PLE lookup adapter directly against
     `models/Qwen4-35B-A3B` safetensors shards (for lossless vs HayateQuant A/B parity).
  4. `load_real_qwen4_runtime`: Loads official `models/Qwen4-35B-A3B` into `Qwen4Runtime` with
     `TieredMoEBank` (`k_hot` pinned in RAM, cold streamed via async `os.pread`), `ShadowPreRouter`
     (Level-0 or trained Level-1 `W_pre`), `HayatePLETable` (or BF16 seek), and `HayateKVCache`.
  5. `load_qwen4_exl3_runtime`: Loads a native + packed EXL3 checkpoint with mixed-rate fused
     gate/up and down experts, using Metal or Vulkan for the packed projections.
"""
from __future__ import annotations

import json
import math
import os
import struct
import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence

import mlx.core as mx
import numpy as np

from .deepseek_loader import EXL3LinearAdapter, EXL3MoEBank
from .hadamard_gptq_moe import (
    MixedBitrateHadamardLinear,
    PackedBitBucket,
    QuantizedLinear,
)
from .hayate import HayatePLETable, HayateQuantizer, _HPLE_MAGIC
from .metal_kernels import get_active_backend
from .qwen4_runtime import (
    GDNWeights,
    HyperConnectionWeights,
    PLEWeights,
    QSAWeights,
    Qwen4Config,
    Qwen4LayerWeights,
    Qwen4ModelWeights,
    Qwen4Runtime,
    _build_resident_moe,
    _resolve_qwen4_backend,
)
from .tiered_moe import ShadowPreRouter, TieredMoEBank
from .zig_io_backend import bf16_bits_to_fp32, get_zig_io_backend

if TYPE_CHECKING:
    from .qwen4_vision import VisionEncoder
    from .vulkan_backend import VulkanBackend


class SafetensorsReader:
    """Fast header-indexed safetensors reader with minimal RAM footprint."""

    def __init__(self, model_dir: str | Path, *, allow_unindexed: bool = False, only_shard: str | None = None):
        self.model_dir = Path(model_dir)
        self._hdrs: dict[str, tuple[dict, int]] = {}
        index_path = self.model_dir / "model.safetensors.index.json"
        if only_shard is not None:
            self.weight_map = {key: only_shard for key in self._hdr(only_shard)[0] if key != "__metadata__"}
        elif allow_unindexed and not index_path.is_file():
            self.weight_map: dict[str, str] = {}
            for path in sorted(self.model_dir.glob("*.safetensors")):
                for key in self._hdr(path.name)[0]:
                    if key == "__metadata__":
                        continue
                    if key in self.weight_map:
                        raise ValueError(f"Duplicate tensor {key!r} in {self.model_dir}")
                    self.weight_map[key] = path.name
            if not self.weight_map:
                raise FileNotFoundError(f"No safetensors weights found in {self.model_dir}")
        else:
            self.weight_map = json.loads(index_path.read_text())["weight_map"]

    def _hdr(self, shard: str) -> tuple[dict, int]:
        if shard not in self._hdrs:
            p = self.model_dir / shard
            with p.open("rb", buffering=0) as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self._hdrs[shard] = (hdr, 8 + hlen)
        return self._hdrs[shard]

    def read_mx(self, key: str) -> mx.array:
        shard = self.weight_map[key]
        hdr, base = self._hdr(shard)
        meta = hdr[key]
        o0, o1 = meta["data_offsets"]
        dt, shape = meta["dtype"], meta["shape"]
        dtypes = {"BF16": "<u2", "F32": "<f4", "F16": "<f2", "I16": "<i2", "U16": "<u2", "I64": "<i8"}
        if dt not in dtypes:
            raise ValueError(f"Unsupported dtype {dt} for {key}")
        dtype = np.dtype(dtypes[dt])
        size = math.prod(shape)
        if o0 < 0 or o1 - o0 != size * dtype.itemsize:
            raise ValueError(f"Safetensors offsets disagree with shape for {key}")
        # Read directly into one NumPy allocation, without an additional raw
        # bytes copy of large projection or vocabulary tensors.
        with (self.model_dir / shard).open("rb") as f:
            f.seek(base + o0)
            data = np.fromfile(f, dtype=dtype, count=size)
        value = mx.array(data.reshape(shape))
        return value.view(mx.bfloat16) if dt == "BF16" else value

    def __getitem__(self, key: str) -> mx.array:
        value = self.read_mx(key)
        # Do not publish a lazy view tied to the loading thread's MLX stream.
        mx.eval(value)
        return value

    def read_raw_u16(self, key: str) -> tuple[np.ndarray, list[int]]:
        """Read a BF16 tensor directly as raw uint16 NumPy array (ZERO Metal GPU usage)."""
        shard = self.weight_map[key]
        hdr, base = self._hdr(shard)
        meta = hdr[key]
        assert meta["dtype"] == "BF16", f"Expected BF16 for {key}, got {meta['dtype']}"
        o0, o1 = meta["data_offsets"]
        with (self.model_dir / shard).open("rb") as f:
            f.seek(base + o0)
            raw = f.read(o1 - o0)
        shape = [int(d) for d in meta["shape"]]
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape), shape

    def ple_shard_manifest(self) -> list[tuple[int, int, str, int, int, str]]:
        """Return `(start_row, end_row, shard_file, byte_base, dim, dtype)` for all 128 PLE shards."""
        shards = []
        cum = 0
        for s in range(128):
            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            sh = self.weight_map[k]
            hdr, base = self._hdr(sh)
            meta = hdr[k]
            n_rows, dim = int(meta["shape"][0]), int(meta["shape"][1])
            shards.append((cum, cum + n_rows, sh, base + meta["data_offsets"][0], dim, meta["dtype"]))
            cum += n_rows
        return shards


class SafetensorsPLEAdapter:
    """Zero-RAM bit-exact BF16 PLE row reader implementing the `.decode_rows()` interface."""

    def __init__(self, model_dir: str | Path):
        self.reader = SafetensorsReader(model_dir)
        self.manifest = self.reader.ple_shard_manifest()
        self._starts = np.array([m[0] for m in self.manifest], dtype=np.int64)
        self._fds: dict[str, int] = {}
        try:
            for _, _, sh, _, _, _ in self.manifest:
                if sh not in self._fds:
                    self._fds[sh] = os.open(str(self.reader.model_dir / sh), os.O_RDONLY)
        except BaseException:
            self.close()
            raise

    def decode_rows(self, row_ids: np.ndarray | list[int]) -> np.ndarray:
        ids_arr = np.asarray(row_ids, dtype=np.int64)
        orig_shape = ids_arr.shape
        flat_ids = ids_arr.reshape(-1)
        out = np.empty((len(flat_ids), 128), dtype=np.float32)
        shard_idx = np.searchsorted(self._starts, flat_ids, side="right") - 1
        for i, (r, s_i) in enumerate(zip(flat_ids, shard_idx)):
            start_row, _, sh_file, byte_base, dim, _ = self.manifest[int(s_i)]
            lr = int(r - start_row)
            raw = os.pread(self._fds[sh_file], dim * 2, byte_base + lr * dim * 2)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            out[i] = (u16.astype(np.uint32) << 16).view(np.float32)
        return out.reshape(*orig_shape, 128)

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


def load_qwen4_config(model_dir: str | Path) -> Qwen4Config:
    """Build exact `Qwen4Config` from `models/Qwen4-35B-A3B/config.json`."""
    raw = json.loads((Path(model_dir) / "config.json").read_text())
    tc = raw.get("text_config", raw)
    rp = tc.get("rope_parameters", {})
    eos_raw = tc.get("eos_token_id", raw.get("eos_token_id", 248044))
    eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
    ple_ids = tc.get("ple_layer_ids", [2])
    ple_idx = (int(ple_ids[0]) - 1) if ple_ids else None
    return Qwen4Config(
        model_name="Qwen/Qwen4-35B-A3B",
        vocab_size=int(tc["vocab_size"]),
        hidden_size=int(tc["hidden_size"]),
        hc_count=int(tc["hc_count"]),
        hc_lowrank=int(tc["hc_lowrank"]),
        num_hidden_layers=int(tc["num_hidden_layers"]),
        layer_types=list(tc["layer_types"]),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        linear_num_key_heads=int(tc["linear_num_key_heads"]),
        linear_num_value_heads=int(tc["linear_num_value_heads"]),
        linear_key_head_dim=int(tc["linear_key_head_dim"]),
        linear_value_head_dim=int(tc["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
        num_attention_heads=int(tc["num_attention_heads"]),
        num_key_value_heads=int(tc["num_key_value_heads"]),
        head_dim=int(tc["head_dim"]),
        partial_rotary_factor=float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
        rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0))),
        mrope_interleaved=bool(rp.get("mrope_interleaved", True)),
        mrope_section=tuple(int(n) for n in rp.get("mrope_section", (11, 11, 10))),
        vision_start_token_id=int(raw.get("vision_start_token_id", Qwen4Config.vision_start_token_id)),
        vision_end_token_id=int(raw.get("vision_end_token_id", Qwen4Config.vision_end_token_id)),
        image_token_id=int(raw.get("image_token_id", Qwen4Config.image_token_id)),
        video_token_id=int(raw.get("video_token_id", Qwen4Config.video_token_id)),
        num_experts=int(tc["num_experts"]),
        num_experts_per_tok=int(tc["num_experts_per_tok"]),
        moe_intermediate_size=int(tc["moe_intermediate_size"]),
        shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
        norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
        ple_layer_index=ple_idx,
        ngram_size=int(tc["ngram_size"]),
        heads_per_ngram=int(tc["heads_per_ngram"]),
        ngram_vocab_size_base=int(tc["ngram_vocab_size_base"]),
        ple_row_dim=int(tc.get("ple_row_dim", 128)),
        ple_conv_kernel_size=int(tc["ple_conv_kernel_size"]),
        eos_token_id=eos_id,
    )


def pack_qwen4_ple_hple(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    bpw: float = 2.5,
    seed: int = 777,
    chunk_rows: int = 131072,
    use_metal: bool = True,
    verbose: bool = True,
) -> Path:
    """Streaming Qwen4 PLE packer (Metal GPU, or Zig/NumPy with `use_metal=False`)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reader = SafetensorsReader(model_dir)
    manifest = reader.ple_shard_manifest()
    total_rows = manifest[-1][1]
    dim = manifest[0][4]
    block_size = 128
    assert dim == block_size

    q = HayateQuantizer(bpw=bpw, block_size=block_size, seed=seed)
    code_bytes_per_row = q.code_bytes
    scale_bytes_per_row = 2
    row_bytes = code_bytes_per_row + scale_bytes_per_row

    meta = {
        "num_rows": int(total_rows),
        "dim": int(dim),
        "block_size": int(block_size),
        "n_blocks": 1,
        "bpw": float(bpw),
        "seed": int(seed),
        "code_bytes_per_row": int(code_bytes_per_row),
        "scale_bytes_per_row": int(scale_bytes_per_row),
        "row_bytes": int(row_bytes),
        "data_offset": 0,
    }
    prelim = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    data_offset = ((12 + len(prelim) + 16 + 63) // 64) * 64
    meta["data_offset"] = data_offset
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    zig = get_zig_io_backend() if not use_metal else None
    fwd_mx = cb_mx = mids_mx = None
    if use_metal:
        fwd_mx = mx.array(q.fwd_mat, dtype=mx.float32)       # [128, 128]
        cb_mx = mx.array(q.codebook, dtype=mx.float32)       # [K]
        mids_mx = mx.array(q.midpoints, dtype=mx.float32)    # [K-1]
        mx.eval(fwd_mx, cb_mx, mids_mx)

    t0 = time.perf_counter()
    written = 0
    tmp_path = out_path.with_suffix(".hple.tmp")
    with tmp_path.open("wb") as fout:
        fout.write(_HPLE_MAGIC)
        fout.write(struct.pack("<I", len(hdr_bytes)))
        fout.write(hdr_bytes)
        fout.write(b"\x00" * (data_offset - 12 - len(hdr_bytes)))

        for s_idx, (r0, r1, sh_file, byte_base, s_dim, dt) in enumerate(manifest):
            assert dt == "BF16" and s_dim == dim
            n_shard = r1 - r0
            with (reader.model_dir / sh_file).open("rb") as fin:
                fin.seek(byte_base)
                for off in range(0, n_shard, chunk_rows):
                    nr = min(chunk_rows, n_shard - off)
                    raw = fin.read(nr * dim * 2)
                    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(nr, dim)

                    if zig is not None:
                        fout.write(memoryview(zig.encode_chunk(u16, q)))
                        written += nr
                        continue
                    if use_metal:
                        assert fwd_mx is not None and cb_mx is not None and mids_mx is not None
                        v_mx = mx.array(u16).view(mx.bfloat16).astype(mx.float32)
                        rot = v_mx @ fwd_mx
                        rms = mx.sqrt(mx.mean(rot * rot, axis=-1, keepdims=True) + 1e-12)
                        z = rot / rms
                        idx_mx = mx.sum(z[:, :, None] > mids_mx[None, None, :], axis=-1).astype(mx.uint8)
                        zq = cb_mx[idx_mx]
                        num = mx.sum(z * zq, axis=-1, keepdims=True)
                        den = mx.sum(zq * zq, axis=-1, keepdims=True) + 1e-12
                        eff_scale_mx = (rms * (num / den)).reshape(-1).astype(mx.float16)
                        mx.eval(idx_mx, eff_scale_mx)
                        packed = q.pack_indices(np.asarray(idx_mx, dtype=np.uint8))
                        scales_np = np.asarray(eff_scale_mx, dtype=np.float16)
                    else:
                        packed, scales_np = q.encode_blocks(bf16_bits_to_fp32(u16))

                    row_buf = np.empty((nr, row_bytes), dtype=np.uint8)
                    row_buf[:, :code_bytes_per_row] = packed
                    row_buf[:, code_bytes_per_row:] = np.ascontiguousarray(scales_np).view(np.uint8).reshape(nr, 2)
                    fout.write(row_buf.tobytes())
                    written += nr

            if verbose and ((s_idx + 1) % 16 == 0 or s_idx == len(manifest) - 1):
                dt_s = time.perf_counter() - t0
                pct = 100.0 * written / total_rows
                rate = (written * dim * 2 / 1e9) / max(dt_s, 1e-6)
                print(
                    f"[hple-pack] shard {s_idx+1:3d}/128 | {pct:5.1f}% ({written:,}/{total_rows:,} rows) "
                    f"| {dt_s:.1f}s | {rate:.2f} GB/s BF16 eq",
                    flush=True,
                )

    assert written == total_rows, f"Expected {total_rows}, wrote {written}"
    tmp_path.replace(out_path)
    if verbose:
        gb = out_path.stat().st_size / 1e9
        bf16_gb = total_rows * dim * 2 / 1e9
        print(
            f"[hple-pack] DONE -> {out_path} ({gb:.2f} GB vs {bf16_gb:.2f} GB BF16 = {bf16_gb/gb:.2f}x shrink) "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    return out_path


def pack_qwen4_zmoe_slabs(
    model_dir: str | Path,
    slabs_dir: str | Path,
    *,
    hot_ranks_by_layer: dict[int, Sequence[int]] | None = None,
    layers: Sequence[int] | None = None,
    verbose: bool = True,
) -> Path:
    """Pack Qwen4-35B-A3B routed MoE layers into `.zmoe` BF16 binary slabs (ZERO GPU, pure CPU/SSD!)."""
    from .tiered_moe import _ZMOE_MAGIC

    slabs_dir = Path(slabs_dir)
    slabs_dir.mkdir(parents=True, exist_ok=True)
    reader = SafetensorsReader(model_dir)
    cfg = load_qwen4_config(model_dir)
    hot_ranks_by_layer = hot_ranks_by_layer or {}
    layer_list = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)

    t0 = time.perf_counter()
    for L in layer_list:
        out = slabs_dir / f"layer_{L:02d}.zmoe"
        if out.exists() and out.stat().st_size > 1_000_000:
            continue
        pfx = f"model.language_model.layers.{L}"
        gu_u16, gu_shape = reader.read_raw_u16(f"{pfx}.mlp.experts.gate_up_proj")
        dn_u16, dn_shape = reader.read_raw_u16(f"{pfx}.mlp.experts.down_proj")
        num_experts, two_inter, hidden_size = gu_shape
        intermediate_size = two_inter // 2
        assert dn_shape == [num_experts, hidden_size, intermediate_size]

        gu_bytes = two_inter * hidden_size * 2
        dn_bytes = hidden_size * intermediate_size * 2
        expert_bytes = gu_bytes + dn_bytes
        hot_ids = [int(e) for e in hot_ranks_by_layer.get(L, range(num_experts))]

        meta = {
            "model_family": "qwen4_moe",
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "dtype": "bfloat16",
            "gate_up_shape": [two_inter, hidden_size],
            "down_shape": [hidden_size, intermediate_size],
            "gate_up_bytes": gu_bytes,
            "down_bytes": dn_bytes,
            "expert_bytes": expert_bytes,
            "hot_expert_ids": hot_ids,
            "data_offset": 0,
        }
        prelim = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        data_offset = ((12 + len(prelim) + 16 + 4095) // 4096) * 4096
        meta["data_offset"] = data_offset
        hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

        tmp = out.with_suffix(".zmoe.tmp")
        with tmp.open("wb") as f:
            f.write(_ZMOE_MAGIC)
            f.write(struct.pack("<I", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.write(b"\x00" * (data_offset - 12 - len(hdr_bytes)))
            for e in range(num_experts):
                f.write(gu_u16[e].tobytes())
                f.write(dn_u16[e].tobytes())
        tmp.replace(out)
        del gu_u16, dn_u16
        if verbose and ((L + 1) % 8 == 0 or L == layer_list[-1]):
            print(
                f"[zmoe-pack] packed layer {L:02d}/{cfg.num_hidden_layers-1} "
                f"({out.stat().st_size/1e9:.2f} GB) | elapsed {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return slabs_dir


def _maybe_load_vision(load_vision: bool, *dirs: str | Path | None) -> VisionEncoder | None:
    """Keep text-only exports usable; prefer the primary export over any fallback."""
    if not load_vision:
        return None
    for directory in dirs:
        if directory is None:
            continue
        root = Path(directory)
        index = root / "model.safetensors.index.json"
        if (root / "vision.safetensors").is_file() or (
            index.is_file()
            and any(key.startswith("model.visual.") for key in json.loads(index.read_text())["weight_map"])
        ):
            from .qwen4_vision import load_qwen4_vision_encoder

            return load_qwen4_vision_encoder(root)
    return None


def load_real_qwen4_runtime(
    model_dir: str | Path,
    slabs_dir: str | Path,
    *,
    k_hot: int = 64,
    hot_ranks_by_layer: dict[int, Sequence[int]] | None = None,
    prerouter_npz: str | Path | None = None,
    prerouter_mode: str = "l0_hc",    # "l0_hc" (zero-training HC-aware!) | "hybrid" | "level1" | "level0" | "none"
    ple_hple_path: str | Path | None = None,
    kv_hayate: tuple[float, float] | None = (4.0, 2.0),
    prefill_chunk_size: int | None = None,
    kv_bits: int | None = None,
    enable_prefetch: bool = True,
    k_prefetch: int | None = 12,
    num_io_workers: int = 4,
    cold_lru_capacity: int = 0,
    f_nocache: bool = False,
    adaptive_prefetch: bool = False,
    verbose: bool = True,
    backend: str = "auto",
    load_vision: bool = True,
) -> Qwen4Runtime:
    """Load real Qwen4, including indexed or separate vision weights unless disabled."""
    _resolve_qwen4_backend(backend, resident=False)
    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    slabs_dir = Path(slabs_dir)
    reader = SafetensorsReader(model_dir)
    cfg = load_qwen4_config(model_dir)
    vision_encoder = _maybe_load_vision(load_vision, model_dir)
    hot_ranks_by_layer = hot_ranks_by_layer or {}

    pre_data = np.load(prerouter_npz) if (prerouter_npz is not None and Path(prerouter_npz).exists()) else None

    if verbose:
        print(
            f"[zord-load] Loading Qwen/Qwen4-35B-A3B | k_hot={k_hot}/256 "
            f"| prerouter={prerouter_mode} | prefetch={enable_prefetch} "
            f"| ple={'hple' if ple_hple_path else 'bf16-seek'} | kv={kv_hayate}",
            flush=True,
        )

    embed_tokens = reader.read_mx("model.language_model.embed_tokens.weight")
    lm_head = reader.read_mx("lm_head.weight")
    final_hc = HyperConnectionWeights(
        hc_norm=reader.read_mx("model.language_model.hyper_connection_mixer.hc_norm.weight"),
        w_down=reader.read_mx("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"),
        w_up=reader.read_mx("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"),
        w_inject=None,
    )
    mx.eval(embed_tokens, lm_head, final_hc.hc_norm, final_hc.w_down, final_hc.w_up)

    layers: list[Qwen4LayerWeights] = []
    for L in range(cfg.num_hidden_layers):
        pfx = f"model.language_model.layers.{L}"
        ltype = cfg.layer_types[L]

        attn_hc = HyperConnectionWeights(
            hc_norm=reader.read_mx(f"{pfx}.attn_hyper_connection.hc_norm.weight"),
            w_down=reader.read_mx(f"{pfx}.attn_hyper_connection.input_mix_weight_down.weight"),
            w_up=reader.read_mx(f"{pfx}.attn_hyper_connection.input_mix_weight_up.weight"),
            w_inject=reader.read_mx(f"{pfx}.attn_hyper_connection.block_inject_weight.weight"),
        )
        mlp_hc = HyperConnectionWeights(
            hc_norm=reader.read_mx(f"{pfx}.mlp_hyper_connection.hc_norm.weight"),
            w_down=reader.read_mx(f"{pfx}.mlp_hyper_connection.input_mix_weight_down.weight"),
            w_up=reader.read_mx(f"{pfx}.mlp_hyper_connection.input_mix_weight_up.weight"),
            w_inject=reader.read_mx(f"{pfx}.mlp_hyper_connection.block_inject_weight.weight"),
        )

        gdn_w: GDNWeights | None = None
        qsa_w: QSAWeights | None = None
        if ltype == "linear_attention":
            gdn_w = GDNWeights(
                w_qkv=reader.read_mx(f"{pfx}.linear_attn.in_proj_qkv.weight"),
                w_z=reader.read_mx(f"{pfx}.linear_attn.in_proj_z.weight"),
                w_b=reader.read_mx(f"{pfx}.linear_attn.in_proj_b.weight"),
                w_a=reader.read_mx(f"{pfx}.linear_attn.in_proj_a.weight"),
                w_conv=reader.read_mx(f"{pfx}.linear_attn.conv1d.weight"),
                dt_bias=reader.read_mx(f"{pfx}.linear_attn.dt_bias"),
                A_log=reader.read_mx(f"{pfx}.linear_attn.A_log"),
                norm_w=reader.read_mx(f"{pfx}.linear_attn.norm.weight"),
                w_out=reader.read_mx(f"{pfx}.linear_attn.out_proj.weight"),
            )
            mx.eval(
                gdn_w.w_qkv, gdn_w.w_z, gdn_w.w_b, gdn_w.w_a, gdn_w.w_conv,
                gdn_w.dt_bias, gdn_w.A_log, gdn_w.norm_w, gdn_w.w_out,
            )
        else:
            qsa_w = QSAWeights(
                w_q=reader.read_mx(f"{pfx}.self_attn.q_proj.weight"),
                w_k=reader.read_mx(f"{pfx}.self_attn.k_proj.weight"),
                w_v=reader.read_mx(f"{pfx}.self_attn.v_proj.weight"),
                w_o=reader.read_mx(f"{pfx}.self_attn.o_proj.weight"),
                q_norm=reader.read_mx(f"{pfx}.self_attn.q_norm.weight"),
                k_norm=reader.read_mx(f"{pfx}.self_attn.k_norm.weight"),
            )
            mx.eval(qsa_w.w_q, qsa_w.w_k, qsa_w.w_v, qsa_w.w_o, qsa_w.q_norm, qsa_w.k_norm)

        ple_w: PLEWeights | None = None
        if cfg.ple_layer_index == L:
            mults = np.asarray(reader.read_mx(f"{pfx}.ple.ple_embedding.layer_multipliers"), dtype=np.int64)
            if ple_hple_path is not None:
                ple_table = HayatePLETable(ple_hple_path, preload_to_ram=False)
            else:
                ple_table = SafetensorsPLEAdapter(model_dir)
            ple_w = PLEWeights(
                multipliers=mults,
                table=ple_table,  # type: ignore[arg-type]
                w_key=reader.read_mx(f"{pfx}.ple.key_proj.weight"),
                w_val=reader.read_mx(f"{pfx}.ple.value_proj.weight"),
                norm_key=reader.read_mx(f"{pfx}.ple.norm_key.weight"),
                norm_query=reader.read_mx(f"{pfx}.ple.norm_query.weight"),
                norm_conv=reader.read_mx(f"{pfx}.ple.norm_conv.weight"),
                conv_w=reader.read_mx(f"{pfx}.ple.conv1d.weight"),
            )
            mx.eval(ple_w.w_key, ple_w.w_val, ple_w.norm_key, ple_w.norm_query, ple_w.norm_conv, ple_w.conv_w)

        g_w = reader.read_mx(f"{pfx}.mlp.gate.weight")
        sh_g = reader.read_mx(f"{pfx}.mlp.shared_expert.gate_proj.weight")
        sh_u = reader.read_mx(f"{pfx}.mlp.shared_expert.up_proj.weight")
        sh_d = reader.read_mx(f"{pfx}.mlp.shared_expert.down_proj.weight")
        sh_gate = reader.read_mx(f"{pfx}.mlp.shared_expert_gate.weight")
        mx.eval(
            attn_hc.hc_norm, attn_hc.w_down, attn_hc.w_up, attn_hc.w_inject,
            mlp_hc.hc_norm, mlp_hc.w_down, mlp_hc.w_up, mlp_hc.w_inject,
            g_w, sh_g, sh_u, sh_d, sh_gate,
        )

        # Configure ShadowPreRouter
        pre_router: ShadowPreRouter | None = None
        if prerouter_mode == "hybrid" and L <= 2 and pre_data is not None and f"W_{L}" in pre_data:
            b_arr = pre_data[f"b_{L}"] if f"b_{L}" in pre_data else None
            pre_router = ShadowPreRouter(pre_data[f"W_{L}"], bias=b_arr, level=1, hc_count=cfg.hc_count)
        elif prerouter_mode == "level1" and pre_data is not None and f"W_{L}" in pre_data:
            b_arr = pre_data[f"b_{L}"] if f"b_{L}" in pre_data else None
            pre_router = ShadowPreRouter(pre_data[f"W_{L}"], bias=b_arr, level=1, hc_count=cfg.hc_count)
        elif prerouter_mode in ("l0_hc", "hybrid", "level0", "level1"):
            pre_router = ShadowPreRouter.from_frozen_gate(g_w, hc_count=cfg.hc_count)

        # Hot expert IDs (prefer explicit override -> prerouter_npz -> slab header)
        hot_ids = None
        if L in hot_ranks_by_layer:
            hot_ids = [int(e) for e in hot_ranks_by_layer[L][:k_hot]]
        elif pre_data is not None and f"hot_ranks_{L}" in pre_data:
            hot_ids = [int(e) for e in pre_data[f"hot_ranks_{L}"][:k_hot]]

        slab_file = slabs_dir / f"layer_{L:02d}.zmoe"
        moe_bank = TieredMoEBank(
            slab_file,
            hot_expert_ids=hot_ids,
            k_hot=k_hot,
            top_k=cfg.num_experts_per_tok,
            pre_router=pre_router,
            num_io_workers=num_io_workers,
            cold_lru_capacity=cold_lru_capacity,
            f_nocache=f_nocache,
            adaptive_prefetch=adaptive_prefetch,
        )

        layers.append(
            Qwen4LayerWeights(
                layer_idx=L,
                layer_type=ltype,
                attn_hc=attn_hc,
                mlp_hc=mlp_hc,
                g_w=g_w,
                sh_g=sh_g,
                sh_u=sh_u,
                sh_d=sh_d,
                sh_gate=sh_gate,
                gdn=gdn_w,
                qsa=qsa_w,
                ple=ple_w,
                moe_bank=moe_bank,
            )
        )

    weights = Qwen4ModelWeights(
        config=cfg,
        embed_tokens=embed_tokens,
        layers=layers,
        final_hc=final_hc,
        lm_head=lm_head,
        dtype=mx.bfloat16,
    )
    rt = Qwen4Runtime(
        weights,
        kv_hayate=kv_hayate,
        kv_block_size=128,
        prefill_chunk_size=prefill_chunk_size,
        kv_bits=kv_bits,
        use_gdn_kernel=True,
        enable_prefetch=enable_prefetch,
        use_mlphc_prefetch=(prerouter_mode in ("l0_hc", "hybrid")),
        k_prefetch=k_prefetch,
        vision_encoder=vision_encoder,
        own_projection_weights=True,
    )
    mx.clear_cache()
    if verbose:
        print(f"[zord-load] Ready in {time.perf_counter()-t0:.1f}s | RSS={rt.get_metrics()['ram_rss_mb']:.1f} MB", flush=True)
    return rt


def _maybe_quant_dense(w: mx.array, bits: int | None, group_size: int = 64):
    if bits is None or w.ndim != 2 or int(w.shape[-1]) % group_size != 0:
        return w
    return QuantizedLinear.from_dense(w, bits=bits, group_size=group_size)


def load_megazord_qwen4(
    export_dir: str | Path,
    *,
    ple_hple_path: str | Path | None = None,
    fallback_model_dir: str | Path | None = None,
    kv_hayate: tuple[float, float] | None = None,
    prefill_chunk_size: int | None = None,
    kv_bits: int | None = None,
    quantize_dense_bits: int | None = None,
    verbose: bool = True,
    backend: str = "auto",
    load_vision: bool = True,
) -> Qwen4Runtime:
    """Load exported resident Hadamard-GPTQ `HERO+w2` Megazord-Qwen4 into `Qwen4Runtime`.

    Pass `quantize_dense_bits=8` (or `6`/`4`) to quantize dense BF16 projections (`w_qkv/z/out`,
    `w_q/k/v/o`, shared expert, `lm_head`, `embed_tokens`) into native `QuantizedLinear`,
    cutting active dense bytes/token from 4.6 GB -> ~1.9 GB (>2x bandwidth ceiling).
    `backend="vulkan"` moves routed experts, affine dense projections, and
    single-token GDN to Vulkan.
    Vision uses the export or fallback model directory unless `load_vision=False`.
    """
    vulkan = _resolve_qwen4_backend(backend, resident=True)
    vision_encoder = _maybe_load_vision(load_vision, export_dir, fallback_model_dir)
    with ExitStack() as cleanup:
        rt = _load_megazord_qwen4(
            export_dir,
            ple_hple_path=ple_hple_path,
            fallback_model_dir=fallback_model_dir,
            kv_hayate=kv_hayate,
            prefill_chunk_size=prefill_chunk_size,
            kv_bits=kv_bits,
            quantize_dense_bits=quantize_dense_bits,
            verbose=verbose,
            vulkan=vulkan,
            cleanup=cleanup,
        )
        rt.vision_encoder = vision_encoder
        cleanup.pop_all()  # Ownership transfers to rt.close().
    return rt


def _load_megazord_qwen4(
    export_dir: str | Path,
    *,
    ple_hple_path: str | Path | None,
    fallback_model_dir: str | Path | None,
    kv_hayate: tuple[float, float] | None,
    prefill_chunk_size: int | None,
    kv_bits: int | None,
    quantize_dense_bits: int | None,
    verbose: bool,
    vulkan: VulkanBackend | None,
    cleanup: ExitStack,
) -> Qwen4Runtime:
    t0 = time.perf_counter()
    export_dir = Path(export_dir)
    qcfg = json.loads((export_dir / "quantization_config.json").read_text())
    cfg = load_qwen4_config(export_dir)
    cfg.model_name = qcfg.get("model_name", cfg.model_name)
    if vulkan is not None and (cfg.hidden_size % 64 or cfg.moe_intermediate_size % 64):
        raise ValueError("Vulkan routed expert input dimensions must be multiples of 64")

    qd = quantize_dense_bits
    if qd is not None and qd not in (4, 6, 8):
        raise ValueError("quantize_dense_bits must be 4, 6, 8 or None")
    # Only the shard header is retained. Every converted tensor becomes
    # collectible as soon as its affine buffers have been materialized.
    dense = SafetensorsReader(export_dir, only_shard="dense.safetensors")
    embed_tokens = _maybe_quant_dense(dense["model.language_model.embed_tokens.weight"], qd)
    if qd is not None:
        mx.clear_cache()
    lm_head = _maybe_quant_dense(dense["lm_head.weight"], qd)
    if qd is not None:
        mx.clear_cache()
    final_hc = HyperConnectionWeights(
        hc_norm=dense["model.language_model.hyper_connection_mixer.hc_norm.weight"],
        w_down=dense["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"],
        w_up=dense["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"],
        w_inject=None,
    )

    gu_tiers = qcfg["gu_tiers"]
    dn_tiers = qcfg["dn_tiers"]
    gs = int(qcfg.get("group_size", 64))

    layers: list[Qwen4LayerWeights] = []
    for L in range(cfg.num_hidden_layers):
        pfx = f"model.language_model.layers.{L}"
        ltype = cfg.layer_types[L]
        attn_hc = HyperConnectionWeights(
            hc_norm=dense[f"{pfx}.attn_hyper_connection.hc_norm.weight"],
            w_down=dense[f"{pfx}.attn_hyper_connection.input_mix_weight_down.weight"],
            w_up=dense[f"{pfx}.attn_hyper_connection.input_mix_weight_up.weight"],
            w_inject=dense[f"{pfx}.attn_hyper_connection.block_inject_weight.weight"],
        )
        mlp_hc = HyperConnectionWeights(
            hc_norm=dense[f"{pfx}.mlp_hyper_connection.hc_norm.weight"],
            w_down=dense[f"{pfx}.mlp_hyper_connection.input_mix_weight_down.weight"],
            w_up=dense[f"{pfx}.mlp_hyper_connection.input_mix_weight_up.weight"],
            w_inject=dense[f"{pfx}.mlp_hyper_connection.block_inject_weight.weight"],
        )
        gdn_w = None
        qsa_w = None
        if ltype == "linear_attention":
            gdn_w = GDNWeights(
                w_qkv=_maybe_quant_dense(dense[f"{pfx}.linear_attn.in_proj_qkv.weight"], qd),
                w_z=_maybe_quant_dense(dense[f"{pfx}.linear_attn.in_proj_z.weight"], qd),
                w_b=dense[f"{pfx}.linear_attn.in_proj_b.weight"],
                w_a=dense[f"{pfx}.linear_attn.in_proj_a.weight"],
                w_conv=dense[f"{pfx}.linear_attn.conv1d.weight"],
                dt_bias=dense[f"{pfx}.linear_attn.dt_bias"],
                A_log=dense[f"{pfx}.linear_attn.A_log"],
                norm_w=dense[f"{pfx}.linear_attn.norm.weight"],
                w_out=_maybe_quant_dense(dense[f"{pfx}.linear_attn.out_proj.weight"], qd),
            )
        else:
            qsa_w = QSAWeights(
                w_q=_maybe_quant_dense(dense[f"{pfx}.self_attn.q_proj.weight"], qd),
                w_k=_maybe_quant_dense(dense[f"{pfx}.self_attn.k_proj.weight"], qd),
                w_v=_maybe_quant_dense(dense[f"{pfx}.self_attn.v_proj.weight"], qd),
                w_o=_maybe_quant_dense(dense[f"{pfx}.self_attn.o_proj.weight"], qd),
                q_norm=dense[f"{pfx}.self_attn.q_norm.weight"],
                k_norm=dense[f"{pfx}.self_attn.k_norm.weight"],
            )

        ple_w = None
        if L == cfg.ple_layer_index:
            mults = np.asarray(dense[f"{pfx}.ple.ple_embedding.layer_multipliers"], dtype=np.int64)
            if ple_hple_path is not None:
                ple_table: HayatePLETable | SafetensorsPLEAdapter = HayatePLETable(
                    ple_hple_path, preload_to_ram=False
                )
            elif fallback_model_dir is not None:
                ple_table = SafetensorsPLEAdapter(fallback_model_dir)
            else:
                raise ValueError(
                    "load_megazord_qwen4 requires `ple_hple_path` (or `fallback_model_dir` for BF16 seek)"
                )
            cleanup.callback(ple_table.close)
            ple_w = PLEWeights(
                multipliers=mults,
                table=ple_table,  # type: ignore[arg-type]
                w_key=dense[f"{pfx}.ple.key_proj.weight"],
                w_val=dense[f"{pfx}.ple.value_proj.weight"],
                norm_key=dense[f"{pfx}.ple.norm_key.weight"],
                norm_query=dense[f"{pfx}.ple.norm_query.weight"],
                norm_conv=dense[f"{pfx}.ple.norm_conv.weight"],
                conv_w=dense[f"{pfx}.ple.conv1d.weight"],
            )

        rm_L = mx.load(str(export_dir / f"routed_L{L:02d}.safetensors"))
        mx.eval(rm_L)
        gu_bkts = [
            PackedBitBucket(
                bits=int(b),
                group_size=gs,
                expert_ids=np.asarray(rm_L[f"gu.b{bi}.expert_ids"], dtype=np.int32),
                w_q=rm_L[f"gu.b{bi}.weight"],
                scales=rm_L[f"gu.b{bi}.scales"],
                biases=rm_L[f"gu.b{bi}.biases"],
            )
            for bi, (_, b) in enumerate(gu_tiers)
        ]
        dn_bkts = [
            PackedBitBucket(
                bits=int(b),
                group_size=gs,
                expert_ids=np.asarray(rm_L[f"dn.b{bi}.expert_ids"], dtype=np.int32),
                w_q=rm_L[f"dn.b{bi}.weight"],
                scales=rm_L[f"dn.b{bi}.scales"],
                biases=rm_L[f"dn.b{bi}.biases"],
            )
            for bi, (_, b) in enumerate(dn_tiers)
        ]
        qmoe = _build_resident_moe(
            MixedBitrateHadamardLinear(cfg.num_experts, gu_bkts),
            MixedBitrateHadamardLinear(cfg.num_experts, dn_bkts),
            cfg.hidden_size,
            vulkan=vulkan,
            cleanup=cleanup,
        )
        del rm_L, gu_bkts, dn_bkts

        layers.append(
            Qwen4LayerWeights(
                layer_idx=L,
                layer_type=ltype,
                attn_hc=attn_hc,
                mlp_hc=mlp_hc,
                g_w=dense[f"{pfx}.mlp.gate.weight"],
                sh_g=_maybe_quant_dense(dense[f"{pfx}.mlp.shared_expert.gate_proj.weight"], qd),
                sh_u=_maybe_quant_dense(dense[f"{pfx}.mlp.shared_expert.up_proj.weight"], qd),
                sh_d=_maybe_quant_dense(dense[f"{pfx}.mlp.shared_expert.down_proj.weight"], qd),
                sh_gate=dense[f"{pfx}.mlp.shared_expert_gate.weight"],
                gdn=gdn_w,
                qsa=qsa_w,
                ple=ple_w,
                moe_bank=qmoe,
            )
        )
        if qd is not None:
            mx.clear_cache()

    weights = Qwen4ModelWeights(
        config=cfg,
        embed_tokens=embed_tokens,
        layers=layers,
        final_hc=final_hc,
        lm_head=lm_head,
        dtype=mx.bfloat16,
    )
    rt = Qwen4Runtime(
        weights,
        kv_hayate=kv_hayate,
        kv_block_size=128,
        prefill_chunk_size=prefill_chunk_size,
        kv_bits=kv_bits,
        use_gdn_kernel=True,
        enable_prefetch=False,
        own_projection_weights=True,
        vulkan=vulkan,
    )
    mx.clear_cache()
    if verbose:
        sched = qcfg.get("schedule", "megazord")
        gb = float(qcfg.get("total_backbone_gb", 0.0))
        print(
            f"[megazord-load] Loaded {cfg.model_name} ({sched}, {gb:.2f} GB backbone) "
            f"in {time.perf_counter()-t0:.1f}s | RSS={rt.get_metrics()['ram_rss_mb']:.0f} MB",
            flush=True,
        )
    return rt


class _EXL3Projection(Protocol):
    in_features: int
    out_features: int

    def __call__(self, x: mx.array) -> mx.array: ...


class _Qwen4EXL3Reader(SafetensorsReader):
    def __init__(self, model_dir: Path, vulkan: VulkanBackend | None):
        super().__init__(model_dir, allow_unindexed=True)
        self.vulkan = vulkan

    def require_all_experts(self, cfg: Qwen4Config) -> None:
        for layer in range(cfg.num_hidden_layers):
            for expert in range(cfg.num_experts):
                for projection in ("gate_up", "down"):
                    prefix = f"layers.{layer}.experts.{expert}.{projection}"
                    for suffix in ("trellis", "suh", "svh"):
                        key = f"{prefix}.{suffix}"
                        shard = self.weight_map.get(key)
                        if shard is None or key not in self._hdr(shard)[0]:
                            raise ValueError(f"Missing checkpoint tensor {key!r}")

    def read_mx(self, key: str) -> mx.array:
        value = super().read_mx(key)
        # BF16 is created by a lazy bit view; materialize that view before
        # a serving thread can use it on its own stream.
        if value.dtype == mx.bfloat16:
            mx.eval(value)
        return value

    def read_exl3(self, prefix: str, cleanup: ExitStack, *, resident: bool = True) -> _EXL3Projection:
        args = tuple(self.read_mx(f"{prefix}.{suffix}") for suffix in ("trellis", "suh", "svh"))
        bias, out_scales = (
            self.read_mx(f"{prefix}.{key}") if f"{prefix}.{key}" in self.weight_map else None
            for key in ("bias", "out_scales")
        )
        if self.vulkan is None:
            return EXL3LinearAdapter(*args, bias=bias, out_scales=out_scales)
        from .vulkan_backend import VulkanEXL3Linear

        linear = VulkanEXL3Linear(*args, bias=bias, out_scales=out_scales,
                                  backend=self.vulkan, resident=resident)
        cleanup.callback(linear.close)
        return linear

    def read_projection(self, prefix: str, cleanup: ExitStack, *, dense_bits=None) -> _EXL3Projection | mx.array:
        if f"{prefix}.trellis" in self.weight_map:
            return self.read_exl3(prefix, cleanup)
        return _maybe_quant_dense(self.read_mx(f"{prefix}.weight"), dense_bits)


class _Qwen4EXL3Runtime(Qwen4Runtime):
    # The base runtime owns the MoE banks and PLE table; also close Vulkan
    # projections not belonging to a bank (attention, shared experts, head).
    _dense_cleanup: ExitStack

    def _fuse_projection_group(self, weights):
        if not all(type(w) is EXL3LinearAdapter and w._native_mul1 for w in weights):
            return super()._fuse_projection_group(weights)
        first = weights[0]
        if not all(w.bpw == first.bpw and w.in_features == first.in_features
                   and all((getattr(w, key) is None) == (getattr(first, key) is None)
                           for key in ("out_scales", "bias"))
                   for w in weights[1:]):
            return None
        if not all(w.suh is first.suh or bool(mx.array_equal(w.suh, first.suh).item()) for w in weights[1:]):
            return None
        trellis = mx.concatenate([w.trellis.view(mx.uint16) for w in weights], axis=1)
        svh = mx.concatenate([w.svh for w in weights])
        extras = {key: mx.concatenate([getattr(w, key) for w in weights])
                  for key in ("out_scales", "bias") if getattr(first, key) is not None}
        mx.eval(trellis, svh, *extras.values())
        splits = tuple(sum(w.out_features for w in weights[:j]) for j in range(1, len(weights)))
        return EXL3LinearAdapter(trellis, first.suh, svh, chunk_size=first.chunk_size, **extras), splits

    def _view_fused_projection(self, packed, start, stop):
        if type(packed) is not EXL3LinearAdapter:
            return super()._view_fused_projection(packed, start, stop)
        t, v = packed.trellis[:, start // 16:stop // 16], packed.svh[start:stop]
        extras = {key: getattr(packed, key)[start:stop] for key in ("out_scales", "bias")
                  if getattr(packed, key) is not None}
        mx.eval(t, v, *extras.values())
        return EXL3LinearAdapter(t, packed.suh, v, chunk_size=packed.chunk_size, **extras)

    def close(self) -> None:
        with self._dense_cleanup:
            super().close()


def inspect_qwen4_exl3_runtime(
    exl3_dir: str | Path, *, ple_hple_path: str | Path | None = None,
    routed_layers: Sequence[int] | None = None,
):
    """Return the native Qwen4 config after header-only EXL3 inspection.

    Pass ``routed_layers=(0,)`` to inspect the dense shard and layer 0 of
    an incomplete Nano export without requiring an HPLE table.
    """
    from .vulkan_loader import inspect_vulkan_qwen4_exl3

    return inspect_vulkan_qwen4_exl3(exl3_dir, ple_hple_path=ple_hple_path, routed_layers=routed_layers)


def load_qwen4_exl3_runtime(
    exl3_dir: str | Path,
    *,
    ple_hple_path: str | Path | None = None,
    kv_hayate: tuple[float, float] | None = None,
    prefill_chunk_size: int | None = None,
    kv_bits: int | None = None,
    quantize_dense_bits: int | None = None,
    backend: str = "auto",
    load_vision: bool = True,
) -> Qwen4Runtime:
    """Load Qwen4 EXL3; ``auto`` prefers native Metal, then Vulkan.

    Native tensors and packed dense stems use the official Qwen4 names. Routed
    matrices use ``layers.{L}.experts.{E}.{gate_up,down}``. Each EXL3 matrix
    stores ``.trellis``, ``.suh``, ``.svh`` and optional ``.out_scales``/``.bias``.
    PLE stays external: a model with PLE enabled requires a matching ``.hple``.
    `quantize_dense_bits` affects native projection/embedding fallbacks, not EXL3 tensors.
    """
    from .vulkan_loader import _qwen_exl3_quantization, _qwen_hple

    if quantize_dense_bits is not None and quantize_dense_bits not in (4, 6, 8):
        raise ValueError("quantize_dense_bits must be 4, 6, 8 or None")
    if backend not in ("auto", "metal", "vulkan"):
        raise ValueError("backend must be 'auto', 'metal', or 'vulkan'")
    root = Path(exl3_dir)
    cfg = load_qwen4_config(root)
    if len(cfg.layer_types) != cfg.num_hidden_layers:
        raise ValueError("Qwen4 layer_types must cover all configured layers")
    if cfg.ple_layer_index is not None and not 0 <= cfg.ple_layer_index < cfg.num_hidden_layers:
        raise ValueError("Qwen4 PLE layer index is out of range")
    qcfg = _qwen_exl3_quantization(root)
    if cfg.ple_layer_index is not None:
        if ple_hple_path is None:
            raise ValueError("Qwen4 EXL3 with PLE enabled requires `ple_hple_path` (--hple)")
        _qwen_hple(root, cfg, ple_hple_path)
    cfg.model_name = qcfg.get("model_name", cfg.model_name)
    reader = _Qwen4EXL3Reader(root, None)
    reader.require_all_experts(cfg)
    if backend == "auto":
        try:
            get_active_backend("metal")
        except RuntimeError:
            backend = "vulkan"
        else:
            backend = "metal"
    vulkan = reader.vulkan = _resolve_qwen4_backend(backend, resident=True)
    vision_encoder = _maybe_load_vision(load_vision, root)
    native = reader.read_mx
    stem = "model.language_model"
    # Each resident projection uses up to four Vulkan allocations. Avoid tens of
    # thousands of allocations on a full 40x256-expert checkpoint; retain packed
    # weights on the host and reuse native staging for large routed banks.
    resident_experts = 2 * cfg.num_hidden_layers * cfg.num_experts <= 512

    def hc(prefix: str, inject: bool = True) -> HyperConnectionWeights:
        return HyperConnectionWeights(
            hc_norm=native(f"{prefix}.hc_norm.weight"),
            w_down=native(f"{prefix}.input_mix_weight_down.weight"),
            w_up=native(f"{prefix}.input_mix_weight_up.weight"),
            w_inject=native(f"{prefix}.block_inject_weight.weight") if inject else None,
        )

    with ExitStack() as dense_cleanup, ExitStack() as layer_cleanup:
        def proj(prefix: str):
            return reader.read_projection(prefix, dense_cleanup, dense_bits=quantize_dense_bits)

        layers: list[Qwen4LayerWeights] = []
        for layer_idx, layer_type in enumerate(cfg.layer_types):
            prefix = f"{stem}.layers.{layer_idx}"
            gdn, qsa, ple = None, None, None
            if layer_type == "linear_attention":
                p = f"{prefix}.linear_attn"
                gdn = GDNWeights(
                    w_qkv=proj(f"{p}.in_proj_qkv"), w_z=proj(f"{p}.in_proj_z"),
                    w_b=proj(f"{p}.in_proj_b"), w_a=proj(f"{p}.in_proj_a"),
                    w_conv=native(f"{p}.conv1d.weight"), dt_bias=native(f"{p}.dt_bias"),
                    A_log=native(f"{p}.A_log"), norm_w=native(f"{p}.norm.weight"),
                    w_out=proj(f"{p}.out_proj"),
                )
            elif layer_type == "full_attention":
                p = f"{prefix}.self_attn"
                qsa = QSAWeights(
                    w_q=proj(f"{p}.q_proj"), w_k=proj(f"{p}.k_proj"),
                    w_v=proj(f"{p}.v_proj"), w_o=proj(f"{p}.o_proj"),
                    q_norm=native(f"{p}.q_norm.weight"), k_norm=native(f"{p}.k_norm.weight"),
                )
            else:
                raise ValueError(f"Unsupported Qwen4 layer type {layer_type!r}")

            if layer_idx == cfg.ple_layer_index:
                p = f"{prefix}.ple"
                table = HayatePLETable(ple_hple_path, preload_to_ram=False)
                layer_cleanup.callback(table.close)
                if table.dim != cfg.ple_row_dim:
                    raise ValueError(f"PLE table row width is {table.dim}, expected {cfg.ple_row_dim}")
                ple = PLEWeights(
                    multipliers=np.asarray(native(f"{p}.ple_embedding.layer_multipliers"), dtype=np.int64),
                    table=table,
                    w_key=native(f"{p}.key_proj.weight"), w_val=native(f"{p}.value_proj.weight"),
                    norm_key=native(f"{p}.norm_key.weight"), norm_query=native(f"{p}.norm_query.weight"),
                    norm_conv=native(f"{p}.norm_conv.weight"), conv_w=native(f"{p}.conv1d.weight"),
                )

            with ExitStack() as expert_cleanup:
                experts = {}
                for expert_id in range(cfg.num_experts):
                    p = f"layers.{layer_idx}.experts.{expert_id}"
                    experts[expert_id] = tuple(
                        reader.read_exl3(f"{p}.{proj_name}", expert_cleanup, resident=resident_experts)
                        for proj_name in ("gate_up", "down")
                    )
                moe = EXL3MoEBank(cfg.num_experts, cfg.hidden_size, experts=experts,
                                 intermediate_size=cfg.moe_intermediate_size)
                layer_cleanup.callback(moe.close)
                expert_cleanup.pop_all()  # Bank owns the expert projections now.

            p = f"{prefix}.mlp"
            layers.append(Qwen4LayerWeights(
                layer_idx=layer_idx, layer_type=layer_type,
                attn_hc=hc(f"{prefix}.attn_hyper_connection"),
                mlp_hc=hc(f"{prefix}.mlp_hyper_connection"),
                g_w=native(f"{p}.gate.weight"),
                sh_g=proj(f"{p}.shared_expert.gate_proj"), sh_u=proj(f"{p}.shared_expert.up_proj"),
                sh_d=proj(f"{p}.shared_expert.down_proj"), sh_gate=proj(f"{p}.shared_expert_gate"),
                gdn=gdn, qsa=qsa, ple=ple, moe_bank=moe,
            ))
            if quantize_dense_bits is not None:
                mx.clear_cache()

        rt = _Qwen4EXL3Runtime(
            Qwen4ModelWeights(
                config=cfg, layers=layers, dtype=mx.bfloat16,
                embed_tokens=_maybe_quant_dense(native(f"{stem}.embed_tokens.weight"), quantize_dense_bits),
                final_hc=hc(f"{stem}.hyper_connection_mixer", inject=False),
                lm_head=proj("lm_head"),
            ),
            kv_hayate=kv_hayate,
            kv_block_size=min(128, cfg.head_dim & -cfg.head_dim),
            prefill_chunk_size=prefill_chunk_size,
            kv_bits=kv_bits,
            enable_prefetch=False,
            vision_encoder=vision_encoder,
            own_projection_weights=True,
            vulkan=vulkan,
        )
        mx.clear_cache()
        rt._dense_cleanup = dense_cleanup.pop_all()
        layer_cleanup.pop_all()  # Qwen4Runtime.close() owns PLE and expert banks.
        return rt
