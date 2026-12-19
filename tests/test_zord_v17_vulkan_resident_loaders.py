"""Exercise the checkpoint format with tiny weights, including a no-MLX process.

The local Megazord export, when present, is inspected by unbuffered header reads
only; it is never mapped, loaded or used for GPU work.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from zord_engine import VulkanBackend
from zord_engine.hayate import HayatePLETable
from zord_engine.vulkan_loader import (
    inspect_vulkan_deepseek_exl3, inspect_vulkan_megazord_qwen4, inspect_vulkan_qwen4_exl3,
    load_vulkan_deepseek_exl3, load_vulkan_megazord_qwen4, load_vulkan_qwen4_exl3,
)
from zord_engine.zig_io_backend import get_zig_io_backend


_H = 128
_VOCAB = 128
_PROMPT = [5, 17]
_QSTEM = "model.language_model"
_REAL_MEG = (Path(__file__).resolve().parents[1] / "work/qwen4_megazord/exports"
             / "Qwen4-35B-A3B-Megazord-MaxShrink-MLX")


def _bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _save(path, tensors, *, metadata=None, transform=None, aligned=True):
    header, chunks, cursor = {}, [], 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for key, (dt, arr) in tensors.items():
        data = np.asarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes()
        chunks.append(data)
        header[key] = dict(dtype=dt, shape=list(arr.shape), data_offsets=[cursor, cursor + len(data)])
        cursor += len(data)
    if transform is not None:
        transform(header)
    data = json.dumps(header, separators=(",", ":")).encode()
    if aligned:
        data += b" " * (-len(data) % 8)
    with path.open("wb") as f:
        f.write(len(data).to_bytes(8, "little"))
        f.write(data)
        f.writelines(chunks)


def _ple_file(path, rng):
    # Tiny 2-gram table with one 128-wide head and first prime 17.
    rows = rng.normal(0, 0.1, size=(17, _H)).astype(np.float32)
    HayatePLETable.pack_array(path, rows, bpw=2.5, backend="numpy").close()


def _writer(root, *, seed=907):
    rng = np.random.default_rng(seed)
    locations = {}

    def w(shard, key, shape, std=0.045):
        shard[key] = ("BF16", _bf16(rng.normal(0, std, size=shape)))

    def pack(shard, key, shape, rate, *, scale=True, bias=False, marker=False, unsigned=False):
        n, k = shape
        words = rng.integers(0, 65536, size=(k // 16, n // 16, int(16 * rate)), dtype=np.uint16)
        shard[f"{key}.trellis"] = ("U16", words) if unsigned else ("I16", words.view(np.int16))
        shard[f"{key}.suh"] = ("F16", (rng.uniform(0.7, 1.3, k) * rng.choice([-1, 1], k)).astype(np.float16))
        shard[f"{key}.svh"] = ("F16", rng.uniform(0.7, 1.3, n).astype(np.float16) * (1 if scale else np.float16(0.06)))
        if scale:
            shard[f"{key}.out_scales"] = ("F32", rng.uniform(0.04, 0.08, n).astype(np.float32))
        if bias:
            arr = rng.uniform(-0.02, 0.02, n).astype(np.float32)
            arr[37] += 0.45  # deterministic winner but remaining logits still depend on all projections
            shard[f"{key}.bias"] = ("BF16", _bf16(arr))
        if marker:
            value = np.asarray(0x83DCD12D, dtype=np.uint32).view(np.int32)
            shard[f"{key}.mul1"] = ("I32", value)

    def save(name, shard, **kwargs):
        _save(root / name, shard, **kwargs)
        locations.update(dict.fromkeys(shard, name))

    return rng, w, pack, save, locations


def _qwen(root, *, megazord=False, indexed=False, ple=True, bad=None, num_experts=3, top_k=2):
    root.mkdir(exist_ok=True)
    rng, w, pack, save, locations = _writer(root)
    cfg = dict(vocab_size=_VOCAB, eos_token_id=[127], hidden_size=_H, hc_count=2, hc_lowrank=16,
               num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
               linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=_H,
               linear_value_head_dim=_H, linear_conv_kernel_dim=2, num_attention_heads=1,
               num_key_value_heads=1, head_dim=_H, num_experts=num_experts, num_experts_per_tok=top_k,
               moe_intermediate_size=_H, shared_expert_intermediate_size=_H,
               ple_layer_ids=[2] if ple else [], ngram_size=2, heads_per_ngram=1, ngram_vocab_size_base=17,
               ple_conv_kernel_size=2, rope_parameters=dict(partial_rotary_factor=0.25, rope_theta=10000000.0))
    _json(root / "config.json", {"text_config": cfg})
    qcfg = dict(model_name="tiny-megazord" if megazord else "tiny-qwen-exl3", quant_method=(
        "hadamard_gptq_herow2_mlx" if megazord else "exl3"))
    if megazord:
        qcfg.update(schedule="had_gptq_herow2_3b2b", group_size=32, hadamard_seed=42, hadamard_block_size=64,
                    gptq_in=True, gu_tiers=[[2, 3], [1, 2]], dn_tiers=[[1, 4], [2, 3]])
    else:
        qcfg["codebook"] = "mul1" if bad != "codebook" else "mul3"
    _json(root / "quantization_config.json", qcfg)
    native = {}

    def hc(p, inject=True):
        w(native, f"{p}.hc_norm.weight", (2 * _H,), 0.02)
        w(native, f"{p}.input_mix_weight_down.weight", (16, 2 * _H))
        w(native, f"{p}.input_mix_weight_up.weight", (2 * _H, 16))
        if inject:
            w(native, f"{p}.block_inject_weight.weight", (2, 2 * _H))

    w(native, f"{_QSTEM}.embed_tokens.weight", (_VOCAB, _H), 0.13)
    hc(f"{_QSTEM}.hyper_connection_mixer", inject=False)
    if megazord:
        w(native, "lm_head.weight", (_VOCAB, _H))
    else:
        head = {}
        pack(head, "lm_head", (_VOCAB, _H), 6, bias=True, unsigned=True, marker=bad == "marker")
        if bad == "marker":
            head["lm_head.mul1"] = ("I32", np.asarray(1, dtype=np.int32))
        save("dense-02.safetensors", head)

    for i in range(2):
        p = f"{_QSTEM}.layers.{i}"
        hc(f"{p}.attn_hyper_connection")
        hc(f"{p}.mlp_hyper_connection")
        w(native, f"{p}.mlp.gate.weight", (num_experts, _H), 0.12)
        w(native, f"{p}.mlp.shared_expert_gate.weight", (1, _H))
        d = native if megazord else {}

        def proj(stem, shape, rate=3.5):
            if megazord:
                w(native, f"{stem}.weight", shape)
            else:
                pack(d, stem, shape, rate)

        for name in ("gate", "up", "down"):
            proj(f"{p}.mlp.shared_expert.{name}_proj", (_H, _H))
        if i == 0:
            a = f"{p}.linear_attn"
            for name, shape in (("in_proj_qkv", (3 * _H, _H)), ("in_proj_z", (_H, _H)), ("out_proj", (_H, _H))):
                proj(f"{a}.{name}", shape, 4)
            for name in ("in_proj_a", "in_proj_b"):
                w(native, f"{a}.{name}.weight", (1, _H))
            w(native, f"{a}.conv1d.weight", (3 * _H, 1, 2), 0.12)
            w(native, f"{a}.dt_bias", (1,))
            native[f"{a}.A_log"] = ("F32", np.array([-0.25], dtype=np.float32))
            w(native, f"{a}.norm.weight", (_H,))
        else:
            a = f"{p}.self_attn"
            for name, shape in (("q", (2 * _H, _H)), ("k", (_H, _H)), ("v", (_H, _H)), ("o", (_H, _H))):
                proj(f"{a}.{name}_proj", shape, 5)
            for name in ("q", "k"):
                w(native, f"{a}.{name}_norm.weight", (_H,), 0.02)
            if ple:
                a = f"{p}.ple"
                native[f"{a}.ple_embedding.layer_multipliers"] = ("I64", np.array([101, 311], dtype=np.int64))
                w(native, f"{a}.key_proj.weight", (2 * _H, _H))
                w(native, f"{a}.value_proj.weight", (_H, _H))
                for name in ("key", "query", "conv"):
                    w(native, f"{a}.norm_{name}.weight", (2 * _H,), 0.02)
                w(native, f"{a}.conv1d.weight", (2 * _H, 1, 2), 0.07)
        routed = {}
        if not megazord:
            save(f"dense-{i:02d}.safetensors", d)
            for e in range(num_experts):
                stem = f"layers.{i}.experts.{e}"
                pack(routed, f"{stem}.gate_up", (2 * _H, _H), (1.5, 2, 2.5)[e % 3], marker=True)
                pack(routed, f"{stem}.down", (_H, _H), (3, 2.5, 1.5)[e % 3], scale=e != 0)
            if bad == "missing" and i == 1:
                routed.pop("layers.1.experts.2.down.svh")
            codebook = "mul3" if bad == "shard-codebook" and i == 1 else "mul1"
            save(f"routed-{i:02d}.safetensors", routed, metadata={"layer": str(i), "codebook": codebook})
        else:
            meta = {"layer": str(i), "rot_seed": "42", "group_size": "32", "gu_n_buckets": "2", "dn_n_buckets": "2",
                    "gptq_in": "True", "schedule": qcfg["schedule"]}
            # Different order and membership per projection; global ID, not
            # bucket order, determines which gate/up and down are paired.
            for name, out, ids in (("gu", 2 * _H, ([2, 0], [1])), ("dn", _H, ([1], [0, 2]))):
                for j, (members, (_, bits)) in enumerate(zip(ids, qcfg[f"{name}_tiers"], strict=True)):
                    key = f"{name}.b{j}"
                    shape = (len(members), out, _H // 32)
                    wrong = bad == "ids" and i == 1 and key == "gu.b1"
                    routed[f"{key}.expert_ids"] = ("I32", np.asarray([2] if wrong else members, dtype=np.int32))
                    routed[f"{key}.weight"] = ("U32", rng.integers(0, 2**32, shape[:-1] + (_H * bits // 32,),
                                                                 dtype=np.uint32))
                    # Underflows in FP16 but not BF16; inspect raw bits too.
                    scale = rng.uniform(0.005, 0.012, shape).astype(np.float32)
                    scale[..., 0] = 2.0**-27
                    routed[f"{key}.scales"] = ("BF16", _bf16(scale))
                    routed[f"{key}.biases"] = ("BF16", _bf16(-scale * ((1 << bits) - 1) / 2))
                    meta[f"{key}.bits"] = str(bits)
            if bad == "metadata" and i == 1:
                meta["gu.b0.bits"] = "4"
            save(f"routed_L{i:02d}.safetensors", routed, metadata=meta, aligned=False)
    if bad == "shape":
        transform = lambda hdr: hdr[f"{_QSTEM}.layers.0.linear_attn.conv1d.weight"].update(shape=[384, 2, 1])
    elif bad == "offsets":
        transform = lambda hdr: hdr[f"{_QSTEM}.embed_tokens.weight"].update(data_offsets=[0, 1])
    else:
        transform = None
    save("dense.safetensors" if megazord else "native.safetensors", native, transform=transform)
    if indexed:
        if bad == "index":
            locations["lm_head.trellis"] = "native.safetensors"
        _json(root / "model.safetensors.index.json", {"weight_map": locations})
    path = root / "layer_1_ple_2.5bpw.hple" if megazord else root / "explicit-ple.hple"
    if ple:
        _ple_file(path, rng)
        if bad == "hple":
            with path.open("r+b") as f:
                f.truncate(path.stat().st_size - 1)
    return path if ple else None


def _deepseek(root, *, indexed=True, engram=False):
    root.mkdir(exist_ok=True)
    rng, w, pack, save, locations = _writer(root, seed=908)
    width = 2 * _H
    cfg = dict(vocab_size=_VOCAB, hidden_size=_H, hc_count=2, hc_lowrank=16, num_hidden_layers=1,
               num_attention_heads=2, q_lora_rank=_H, kv_lora_rank=_H, qk_nope_head_dim=32, qk_rope_head_dim=32,
               v_head_dim=32, eos_token_id=127, n_routed_experts=2, num_experts_per_tok=2,
               moe_intermediate_size=_H, shared_expert_intermediate_size=_H, routing_func="sigmoid",
               engram_layer_indices=[0] if engram else [], ngram_size=2, heads_per_ngram=1, ngram_vocab_size_base=17)
    _json(root / "config.json", cfg)
    _json(root / "quantization_config.json", dict(quant_method="exl3", codebook="mul1", head_bits=6,
                                                model_name="tiny-deepseek-exl3"))
    native, dense, routed, output = {}, {}, {}, {}
    w(native, "model.embed_tokens.weight", (_VOCAB, _H), 0.12)
    pack(output, "head", (_VOCAB, _H), 6, bias=True, marker=True)
    save("dense-01.safetensors", output)

    def hc(p, final=False):
        w(native, f"{p}.hc_norm.weight", (width,), 0.02)
        w(native, f"{p}.{'input_mix_weight_down' if final else 'w_down'}.weight", (16, width))
        w(native, f"{p}.{'input_mix_weight_up' if final else 'w_up'}.weight", (width, 16))
        if not final:
            w(native, f"{p}.w_inject.weight", (2, width))

    p = "model.layers.0"
    a, f = f"{p}.self_attn", f"{p}.mlp"
    hc("model.hyper_connection_mixer", final=True)
    hc(f"{p}.attn_hc")
    hc(f"{p}.mlp_hc")
    pack(dense, f"{a}.q_a_proj", (_H, _H), 4, marker=True)
    pack(dense, f"{a}.q_b_proj", (_H, _H), 5, marker=True)
    w(native, f"{a}.kv_a_proj_with_mqa.weight", (_H + 32, _H))
    pack(dense, f"{a}.kv_b_proj", (_H, _H), 4)
    w(native, f"{a}.o_proj.weight", (_H, 64))
    w(native, f"{a}.q_a_layernorm.weight", (_H,), 0.02)
    w(native, f"{a}.kv_a_layernorm.weight", (_H,), 0.02)
    w(native, f"{f}.gate.weight", (2, _H), 0.12)
    native[f"{f}.gate.e_score_correction_bias"] = ("F32", np.array([0.3, -0.02], dtype=np.float32))
    for name in ("gate", "up", "down"):
        pack(dense, f"{f}.shared_experts.{name}_proj", (_H, _H), 5, marker=True)
        for e in range(2):
            pack(routed, f"{f}.experts.{e}.{name}_proj", (_H, _H), (1, 2.5)[e], marker=True, scale=e != 0)
    if engram:
        e = f"{p}.engram"
        native[f"{e}.layer_multipliers"] = ("I64", np.array([101, 311], dtype=np.int64))
        w(native, f"{e}.key_proj.weight", (width, _H))
        w(native, f"{e}.value_proj.weight", (_H, _H))
        for key in ("key", "query", "conv"):
            w(native, f"{e}.norm_{key}.weight", (width,), 0.02)
        w(native, f"{e}.conv1d.weight", (width, 1, 4))
        _ple_file(root / "engram_L00_2.5bpw.hple", rng)
    save("native.safetensors", native)
    save("dense-00.safetensors", dense)
    save("routed-00.safetensors", routed)
    if indexed:
        _json(root / "model.safetensors.index.json", dict(weight_map=locations))


@pytest.fixture(scope="module")
def live_vulkan():
    vk = VulkanBackend()
    if not vk.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(vk.unavailable_reason)
        pytest.skip(vk.unavailable_reason)
    if get_zig_io_backend() is None:
        pytest.skip("libzord_io is needed for the tiny HPLE fixtures")


def test_real_megazord_headers_only(monkeypatch):
    if not (_REAL_MEG / "dense.safetensors").exists():
        pytest.skip("Local MaxShrink Megazord export is not present")

    def no_device_or_mapping(*args, **kwargs):
        pytest.fail("Header validation tried to initialize Vulkan or map weight data")

    monkeypatch.setattr(np, "memmap", no_device_or_mapping)
    monkeypatch.setattr(VulkanBackend, "__init__", no_device_or_mapping)
    open_path = Path.open
    seen = []

    class HeaderReads:
        def __init__(self, path, f):
            self.path, self.f = path, f
            self.expected = [8] if path.suffix == ".safetensors" else [8, 4]
            self.size_step = len(self.expected)
            self.count = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.f.close()
            if exc_type is None:
                assert self.count == self.size_step + 1
                seen.append(self.path)

        def fileno(self):
            return self.f.fileno()

        def read(self, size):
            assert self.count < len(self.expected) and size == self.expected[self.count]
            self.count += 1
            data = self.f.read(size)
            if self.count == self.size_step:
                self.expected.append(int.from_bytes(data, "little"))
            return data

    def header_reads_only(path, *args, **kwargs):
        if path.suffix not in (".safetensors", ".hple"):
            return open_path(path, *args, **kwargs)
        assert kwargs.get("buffering") == 0
        return HeaderReads(path, open_path(path, *args, **kwargs))

    monkeypatch.setattr(Path, "open", header_reads_only)
    cfg = inspect_vulkan_megazord_qwen4(_REAL_MEG)
    assert (cfg.num_hidden_layers, cfg.ple_layer_index, cfg.num_experts) == (40, 1, 256)
    assert len(seen) == 42  # 40 routed shards, dense shard, and HPLE table; not vision
    assert (cfg.hidden_size, cfg.moe_intermediate_size, cfg.vocab_size) == (2048, 512, 248320)
    assert cfg.model_name.endswith("MaxShrink-MLX")


@pytest.mark.parametrize("megazord,indexed,bad,match", [
    (False, False, "codebook", "mul1"),
    (False, False, "shape", "conv1d.weight"),
    (False, False, "offsets", "Invalid safetensors offsets"),
    (False, True, "missing", r"experts\.2\.down\.svh"),
    (False, True, "index", "does not contain it"),
    (False, True, "shard-codebook", "codebook"),
    (True, False, "metadata", "gu.b0.bits"),
    (True, False, "hple", "Invalid HPLE layout"),
])
def test_header_and_full_load_share_validation(tmp_path, monkeypatch, megazord, indexed, bad, match):
    hple = _qwen(tmp_path, megazord=megazord, indexed=indexed, bad=bad)

    def no_payload(*args, **kwargs):
        pytest.fail("Invalid headers must be rejected before mapping tensor data")

    monkeypatch.setattr(np, "memmap", no_payload)
    fn = ((inspect_vulkan_megazord_qwen4, load_vulkan_megazord_qwen4) if megazord else
          (inspect_vulkan_qwen4_exl3, load_vulkan_qwen4_exl3))
    for validate in fn:
        with pytest.raises(ValueError, match=match):
            validate(tmp_path, ple_hple_path=hple)


def test_required_hple_and_payload_ids_are_checked_separately(tmp_path, monkeypatch):
    hple = _qwen(tmp_path / "exl3")
    with pytest.raises(ValueError, match="requires ple_hple_path"):
        inspect_vulkan_qwen4_exl3(hple.parent)
    bad = tmp_path / "bad-ids"
    _qwen(bad, megazord=True, bad="ids")
    assert inspect_vulkan_megazord_qwen4(bad).num_experts == 3

    def no_device(*args, **kwargs):
        pytest.fail("Invalid expert IDs should fail before device allocation")

    zig = get_zig_io_backend()
    if zig is None:
        pytest.skip("libzord_io required to proceed past PLE opening")
    monkeypatch.setattr(VulkanBackend, "__init__", no_device)
    with pytest.raises(ValueError, match="duplicate or out-of-range expert ID 2"):
        load_vulkan_megazord_qwen4(bad)


def test_exl3_multiplier_is_a_payload_check(tmp_path, monkeypatch):
    _qwen(tmp_path, ple=False, bad="marker")
    cfg = inspect_vulkan_qwen4_exl3(tmp_path)
    assert cfg.ple_layer_index is None

    def no_device(*args, **kwargs):
        pytest.fail("Bad scalar multiplier should fail before device allocation")

    monkeypatch.setattr(VulkanBackend, "__init__", no_device)
    with pytest.raises(ValueError, match="mul1 multiplier for lm_head"):
        load_vulkan_qwen4_exl3(tmp_path)


def test_deepseek_index_or_scan_and_no_payload(tmp_path, monkeypatch):
    _deepseek(tmp_path, engram=True)

    def no_payload(*args, **kwargs):
        pytest.fail("Header inspection must not map any shard")

    monkeypatch.setattr(np, "memmap", no_payload)
    for _ in range(2):
        cfg = inspect_vulkan_deepseek_exl3(tmp_path)
        assert (cfg.model_name, cfg.num_experts, cfg.engram_layer_indices) == ("tiny-deepseek-exl3", 2, (0,))
        index_path = tmp_path / "model.safetensors.index.json"
        index_path.unlink(missing_ok=True)


def test_invalid_bits_rejected_before_io(tmp_path):
    with pytest.raises(ValueError, match="dense_bits"):
        load_vulkan_megazord_qwen4(tmp_path, dense_bits=3)
    with pytest.raises(ValueError, match="kv_bits"):
        load_vulkan_qwen4_exl3(tmp_path, kv_bits=6)
    with pytest.raises(ValueError, match="kv_bits"):
        load_vulkan_deepseek_exl3(tmp_path, kv_bits=6)


def test_tiny_end_to_end_mlx_is_never_imported(tmp_path, live_vulkan):
    megazord, qwen, deepseek = (tmp_path / name for name in ("megazord", "qwen", "deepseek"))
    _qwen(megazord, megazord=True)
    hple = _qwen(qwen, indexed=True)
    _deepseek(deepseek, indexed=False, engram=True)
    assert sum(p.stat().st_size for p in tmp_path.glob("*/*")) < 4_000_000
    code = """
        import builtins
        import sys
        def block(name):
            return name.split('.')[0] in ('mlx', 'mlx_lm', 'exl3_mlx')
        import_ = builtins.__import__
        def no_mlx(name, *args, **kwargs):
            if block(name):
                raise AssertionError('MLX import attempted: ' + name)
            return import_(name, *args, **kwargs)
        builtins.__import__ = no_mlx
        for name in ('mlx', 'mlx_lm', 'exl3_mlx'):
            sys.modules[name] = None

        import numpy as np
        from zord_engine.vulkan_loader import (
            load_vulkan_deepseek_exl3, load_vulkan_megazord_qwen4, load_vulkan_qwen4_exl3,
        )
        from zord_engine.hayate import HayatePLETable
        from zord_engine.vulkan_backend import VulkanBackend
        from zord_engine.vulkan_runtime import VulkanDeepSeekRuntime, VulkanQwen4Runtime
        assert VulkanBackend().supports_resident_projections()
        calls = []
        def track_dispatch(name):
            method = getattr(VulkanBackend, name)
            def tracked(self, *args, **kwargs):
                calls.append(name)
                return method(self, *args, **kwargs)
            setattr(VulkanBackend, name, tracked)
        for name in ('gemv_bf16_resident', 'qmm_dense_affine_resident', 'exl3_mul1_qmm_resident', 'gemv_bf16'):
            track_dispatch(name)
        def no_upload(*args, **kwargs):
            raise AssertionError('loaded projection fell back to host weight upload')
        for name in ('qmm_affine', 'qmm_dense_affine', 'exl3_mul1_qmm'):
            setattr(VulkanBackend, name, no_upload)
        decode = HayatePLETable.decode_rows
        def zig_only(self, ids, *, backend='auto'):
            assert backend == 'zig'
            return decode(self, ids, backend=backend)
        HayatePLETable.decode_rows = zig_only
        plans = [
            (load_vulkan_megazord_qwen4, sys.argv[1], {'dense_bits': 6, 'kv_bits': 8}, VulkanQwen4Runtime),
            (load_vulkan_qwen4_exl3, sys.argv[2], {'ple_hple_path': sys.argv[4], 'dense_bits': 8, 'kv_bits': 4}, VulkanQwen4Runtime),
            (load_vulkan_deepseek_exl3, sys.argv[3], {'kv_bits': 4}, VulkanDeepSeekRuntime),
        ]
        for load, path, kws, kind in plans:
            calls.clear()
            with load(path, **kws) as rt:
                assert isinstance(rt, kind) and rt.kv_bits == kws['kv_bits']
                rt.prefill_chunk_size = 2
                state = rt.new_state()
                first = rt.prefill([5, 17], state)
                assert first.shape == (128,) and first.dtype == np.float32
                assert np.isfinite(first).all() and np.ptp(first) > 0.01
                generated = list(rt.generate([5, 17], max_new_tokens=2))
                assert generated and generated[0] == np.argmax(first)
                second = rt.decode_token(generated[0], state)
                assert np.isfinite(second).all() and state.seq_len == 3
                assert rt.get_metrics()['backend'] == 'vulkan-native'
                if kind is VulkanDeepSeekRuntime:
                    table = rt.weights.layers[0].engram.table
                    assert set(state.engram_conv_states) == {0}
                else:
                    table = rt.weights.layers[1].ple.table
                    assert set(state.ple_conv_states) == {1}
                    assert set(state.gdn_recurrent_states) == {0}
                    if load is load_vulkan_megazord_qwen4:
                        # Expert 2 is the first row in the 3-bit bucket; its
                        # denormal-for-FP16 scale stays as exact BF16 bits.
                        assert rt.weights.layers[0].moe.gu[2].scales[0, 0] == 0x3200
                assert table._fd is not None
                assert 'gemv_bf16_resident' in calls
                if kind is VulkanQwen4Runtime:
                    assert 'gemv_bf16' not in calls   # DeepSeek uses host GEMV for dynamic KV, not weights.
                expected = ('qmm_dense_affine_resident' if load is load_vulkan_megazord_qwen4
                            else 'exl3_mul1_qmm_resident')
                assert expected in calls
            assert table._fd is None
            rt.close()
        assert not any(name.startswith(('mlx.', 'mlx_lm.', 'exl3_mlx.')) for name in sys.modules)
    """
    process = subprocess.run([sys.executable, "-c", textwrap.dedent(code), *map(str, (megazord, qwen, deepseek, hple))],
                             capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stdout + process.stderr


def test_exact_bf16_and_read_only_mapping(tmp_path):
    from zord_engine.vulkan_loader import _Index, _MappedWeights, _dense

    words = np.array([[0x8000, 0x0001, 0x3f81, 0x7fc1]], dtype=np.uint16)
    path = tmp_path / "bits.safetensors"
    _save(path, {"tensor": ("BF16", words)})
    index = _Index.shard(path)
    with ExitStack() as cleanup:
        table = _dense(index.require("tensor", (1, 4)).load(_MappedWeights(cleanup)))
    assert not table.words.flags.writeable
    np.testing.assert_array_equal(table.rows(0).view(np.uint32), words[0].astype(np.uint32) << 16)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_low_bit_hero_uses_original_words_and_bf16_metadata(live_vulkan, bits):
    vk = VulkanBackend()
    rng = np.random.default_rng(bits)
    packed = rng.integers(0, 2**32, size=(3, 3 * bits), dtype=np.uint32)
    # Odd metadata word count; the last BF16 item needs descriptor padding.
    a = rng.normal(size=(1, 96)).astype(np.float32)
    scales = _bf16(np.full((3, 3), 2**-26, dtype=np.float32))
    biases = _bf16(np.full((3, 3), -(2**-25), dtype=np.float32))
    bytes_le = packed.astype("<u4", copy=False).view(np.uint8)
    unpacked = np.unpackbits(bytes_le, bitorder="little", axis=-1)
    codes = unpacked.reshape(len(packed), -1, bits) @ (2 ** np.arange(bits))
    expected = a @ (codes.astype(np.float32) * np.float32(2**-26) - np.float32(2**-25)).T
    host = vk.qmm_dense_affine(a, packed, scales, biases, group_size=32, bits=bits, metadata_dtype="bfloat16")
    np.testing.assert_allclose(host, expected, rtol=1e-5, atol=1e-12)
    with ExitStack() as cleanup:
        handles = []
        for array in (packed, scales, biases):
            handle = vk.buf_create(array)
            handles.append(handle)
            cleanup.callback(vk.buf_destroy, handle)
        resident = vk.qmm_dense_affine_resident(a, *handles, N=3, group_size=32, bits=bits,
                                               metadata_dtype="bfloat16")
        np.testing.assert_array_equal(resident.view(np.uint32), host.view(np.uint32))


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_dense_affine_words_and_bf16_metadata_match_mlx_cpu(bits):
    mx = pytest.importorskip("mlx.core")
    from zord_engine.vulkan_loader import _quantize_affine

    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.11, (13, 128)).astype(np.float32)
    actual = _quantize_affine(_bf16(x), bits, "bfloat16")
    with mx.stream(mx.cpu):
        want = mx.quantize(mx.array(x).astype(mx.bfloat16), group_size=64, bits=bits)
        mx.eval(*want)
    np.testing.assert_array_equal(actual.w_q, np.asarray(want[0]))
    for result, ref in zip((actual.scales, actual.biases), want[1:], strict=True):
        np.testing.assert_array_equal(result, np.asarray(ref.view(mx.uint16)))


@pytest.mark.parametrize("kind", ["megazord", "qwen-exl3", "deepseek-exl3"])
def test_tiny_checkpoint_metal_parity(tmp_path, live_vulkan, kind):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal reference unavailable")
    if kind != "megazord":
        pytest.importorskip("exl3_mlx.linear")
    from zord_engine.deepseek_loader import load_deepseek_exl3_runtime
    from zord_engine.qwen4_loader import load_megazord_qwen4, load_qwen4_exl3_runtime

    if kind == "deepseek-exl3":
        _deepseek(tmp_path)
        metal = load_deepseek_exl3_runtime(tmp_path, backend="metal", load_vision=False, mla_quant=(None, None), verbose=False)
        native_loader, kwargs = load_vulkan_deepseek_exl3, {}
    else:
        megazord = kind == "megazord"
        hple = _qwen(tmp_path, megazord=megazord, indexed=not megazord)
        kwargs = dict(ple_hple_path=hple)
        old_loader = load_megazord_qwen4 if megazord else load_qwen4_exl3_runtime
        metal = old_loader(tmp_path, backend="metal", load_vision=False, **kwargs)
        native_loader = load_vulkan_megazord_qwen4 if megazord else load_vulkan_qwen4_exl3
    with ExitStack() as cleanup:
        cleanup.callback(metal.close)
        native = cleanup.enter_context(native_loader(tmp_path, **kwargs))
        m_state, v_state = metal.new_state(), native.new_state()
        want, got = metal.prefill(_PROMPT, m_state), native.prefill(_PROMPT, v_state)
        expected = []
        for i in range(2):
            np.testing.assert_allclose(got, np.asarray(want), atol=0.025, rtol=0.025)
            token = int(np.argmax(want))
            expected.append(token)
            assert int(np.argmax(got)) == token
            if i == 0:
                assert token != metal.eos_token_id
                want, got = metal.decode_token(token, m_state), native.decode_token(token, v_state)

    code = textwrap.dedent("""
        import json
        import sys
        sys.modules['mlx'] = sys.modules['mlx_lm'] = sys.modules['exl3_mlx'] = None
        from zord_engine import vulkan_loader
        loader, root, options, prompt, expected = sys.argv[1:]
        with getattr(vulkan_loader, loader)(root, **json.loads(options)) as runtime:
            expected = json.loads(expected)
            assert list(runtime.generate(json.loads(prompt), max_new_tokens=len(expected))) == expected
        assert not any(name.startswith('mlx.') for name in sys.modules)
    """)
    options = json.dumps({key: str(val) if isinstance(val, Path) else val for key, val in kwargs.items()})
    process = subprocess.run([sys.executable, "-c", code, native_loader.__name__, str(tmp_path),
                              options, json.dumps(_PROMPT), json.dumps(expected)],
                             capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stdout + process.stderr
