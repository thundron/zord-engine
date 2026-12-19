"""Head-only loader and CLI coverage using tiny checkpoints (no GPU benchmark)."""

import numpy as np
import pytest

from zord_engine import bench, server


@pytest.mark.parametrize("entry", [server, bench])
@pytest.mark.parametrize("model_flag", ["--megazord-dir", "--qwen4-exl3-dir"])
@pytest.mark.parametrize("bits,backend", [(None, "auto"), (6, "vulkan"), (8, "metal")])
def test_cli_forwards_only_explicit_head_bits(monkeypatch, entry, model_flag, bits, backend):
    pytest.importorskip("mlx.core")
    from zord_engine import qwen4_loader

    calls = []
    runtime = object()

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return runtime

    if model_flag == "--megazord-dir":
        monkeypatch.setattr(qwen4_loader, "load_megazord_qwen4", load)
    else:
        monkeypatch.setattr(entry, "load_qwen4_exl3_runtime", load)
    argv = [model_flag, "tiny", "--backend", backend]
    if bits is not None:
        argv += ["--lm-head-bits", str(bits)]
    if entry is server:
        monkeypatch.setattr(entry, "_serve_runtime", lambda *a, **k: None)
    else:
        monkeypatch.setattr(entry, "_benchmark_runtime", lambda *a, **k: {})
        argv += ["--format", "json"]
    entry.main(argv)
    [(path, kwargs)] = calls
    assert path == "tiny" and kwargs["backend"] == backend
    assert kwargs.get("lm_head_bits") == bits
    assert ("lm_head_bits" in kwargs) == (bits is not None)
    assert kwargs.get("quantize_dense_bits") is None


@pytest.mark.parametrize("entry", [server, bench])
@pytest.mark.parametrize("argv, bits, message", [
    (["--synthetic", "--qwen4-exl3-dir", "tiny"], "8", "requires --megazord-dir or --qwen4-exl3-dir"),
    (["--deepseek-exl3-dir", "tiny"], "8", "requires --megazord-dir or --qwen4-exl3-dir"),
    (["--model-dir", "tiny", "--slabs-dir", "slabs"], "8", "requires --megazord-dir or --qwen4-exl3-dir"),
    (["--megazord-dir", "tiny", "--backend", "vulkan-native"], "8", "not supported with --backend vulkan-native"),
    (["--qwen4-exl3-dir", "tiny"], "4", "invalid choice"),
])
def test_cli_rejects_unsupported_head_options(entry, argv, bits, message, capsys):
    with pytest.raises(SystemExit) as exc:
        entry.main([*argv, "--lm-head-bits", bits])
    assert exc.value.code == 2
    assert "--lm-head-bits" in (stderr := capsys.readouterr().err) and message in stderr


@pytest.fixture
def cpu():
    mx = pytest.importorskip("mlx.core")
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield mx
    finally:
        mx.set_default_device(device)


@pytest.mark.parametrize("bits,dense_bits", [(None, None), (6, None), (8, 4)])
def test_megazord_head_quantization(tmp_path, cpu, bits, dense_bits):
    from test_zord_v17_vulkan_resident_loaders import _qwen
    from zord_engine.hadamard_gptq_moe import QuantizedLinear
    from zord_engine.qwen4_loader import load_megazord_qwen4

    _qwen(tmp_path, megazord=True, ple=False)
    rt = load_megazord_qwen4(tmp_path, lm_head_bits=bits, quantize_dense_bits=dense_bits,
                           verbose=False, load_vision=False)
    try:
        assert getattr(rt.weights.embed_tokens, "bits", None) == dense_bits
        if bits is None:
            assert rt.weights.lm_head.dtype == cpu.bfloat16
            return
        assert isinstance(rt.weights.lm_head, QuantizedLinear)
        assert rt.weights.lm_head.bits == bits
        ids = [5, 17]
        want = np.stack([rt.decode_token(token, rt.new_state()) for token in ids])
        got = rt.decode_batch(ids, [rt.new_state() for _ in ids])
        np.testing.assert_allclose(got, want, atol=2e-2, rtol=2e-2)
        expected_ids = np.argmax(want, axis=-1).tolist()
        assert [rt.step_next_token(token, rt.new_state()).item() for token in ids] == expected_ids
        assert rt.decode_batch_tokens(
            ids, [rt.new_state() for _ in ids], temperatures=[0., 0.], top_ps=[1., 1.], rngs=[None, None],
        ) == expected_ids
    finally:
        rt.close()


def test_exl3_dense_head_opt_in_preserves_packed_default(tmp_path, monkeypatch, cpu):
    from test_zord_v17_vulkan_resident_loaders import _qwen
    from zord_engine import qwen4_loader as loader

    for load_qwen4 in (loader.load_qwen4_exl3_runtime, loader.load_megazord_qwen4):
        with pytest.raises(ValueError, match="lm_head_bits must be 6, 8 or None"):
            load_qwen4(tmp_path, lm_head_bits=4)
        with pytest.raises(ValueError, match="backend must be"):
            load_qwen4(tmp_path, lm_head_bits=6, backend="vulkan-native")

    _qwen(tmp_path, ple=False)
    # No hardware backend is needed to load these tiny native/EXL3 buffers on CPU.
    monkeypatch.setattr(loader, "_resolve_qwen4_backend", lambda *a, **k: None)

    def load(**kwargs):
        return loader.load_qwen4_exl3_runtime(tmp_path, backend="metal", load_vision=False, **kwargs)

    with pytest.raises(ValueError, match="requires a dense lm_head.weight"):
        load(lm_head_bits=8)
    rt = load()
    try:
        assert isinstance(rt.weights.lm_head, loader.EXL3LinearAdapter)
    finally:
        rt.close()

    cpu.save_safetensors(str(tmp_path / "dense-02.safetensors"), {
        "lm_head.weight": cpu.ones((128, 128), dtype=cpu.bfloat16),
    })
    rt = load()
    try:
        assert isinstance(rt.weights.lm_head, cpu.array) and rt.weights.lm_head.dtype == cpu.bfloat16
    finally:
        rt.close()

    rt = load(lm_head_bits=8)
    try:
        assert isinstance(rt.weights.lm_head, loader.QuantizedLinear)
        assert rt.weights.lm_head.bits == 8
        assert rt.weights.embed_tokens.dtype == cpu.bfloat16
        assert isinstance(rt.weights.layers[0].gdn.w_qkv, loader.EXL3LinearAdapter)
    finally:
        rt.close()
