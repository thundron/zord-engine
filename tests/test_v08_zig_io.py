"""Synthetic v0.8 integration tests and bounded CPU-only microbenchmarks."""
from __future__ import annotations

import errno
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from zord_engine import (
    HayatePLETable, HayateQuantizer, TieredMoEBank, ZigIOBackend,
    pack_expert_slab, pack_qwen4_ple_hple,
)
from zord_engine.zig_io_backend import bf16_bits_to_fp32, get_zig_io_backend


BITRATES = (2.0, 2.5, 3.0, 4.0)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    bits = x.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def numpy_payload(q: HayateQuantizer, rows: np.ndarray) -> np.ndarray:
    x = bf16_bits_to_fp32(rows) if rows.dtype == np.uint16 else rows
    nr, dim = x.shape
    codes, scales = q.encode_blocks(x.reshape(nr, dim // 128, 128))
    return np.concatenate((codes.reshape(nr, -1), scales.astype("<f2", copy=False).view(np.uint8).reshape(nr, -1)), axis=1)


class TestZigIODispatch(unittest.TestCase):
    def test_missing_library_and_unsupported_block_fall_back(self):
        x = np.random.default_rng(16).standard_normal((12, 128), dtype=np.float32)
        with TemporaryDirectory() as td, patch.dict(os.environ, {"ZORD_IO_LIBRARY": str(Path(td) / "missing")}):
            self.assertFalse(ZigIOBackend().is_available())
            for block_size in (64, 128):
                with self.subTest(block_size=block_size):
                    with HayatePLETable.pack_array(Path(td) / "x.hple", x, block_size=block_size) as table:
                        np.testing.assert_array_equal(table.lookup([2, 4]), table.decode_rows([2, 4], backend="numpy"))
                        with self.assertRaises(ValueError if block_size != 128 else RuntimeError):
                            table.decode_rows([2], backend="zig")
                        with self.assertRaises(ValueError):
                            table.decode_rows([2], backend="metal")


class TestLiveZigIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.zig = get_zig_io_backend()
        if cls.zig is None:
            if os.environ.get("ZORD_IO_REQUIRE_LIVE") == "1":
                raise RuntimeError("Run `zig build -Doptimize=ReleaseFast` in zord_engine/zig_io first")
            raise unittest.SkipTest("Zig I/O shared library not built")

    def test_decode_all_bitrates_multiblock_ids_and_preload(self):
        rows = np.random.default_rng(716).standard_normal((101, 384), dtype=np.float32)
        rows[0] = 0
        ids = np.array([[100, -1, 0, -1, 4, -1], [1, -1, 77, -1, 1, -1]])[:, ::2]
        with TemporaryDirectory() as td:
            for bpw in BITRATES:
                with self.subTest(bpw=bpw):
                    p = Path(td) / "decode.hple"
                    with HayatePLETable.pack_array(p, rows, bpw=bpw, backend="numpy") as table:
                        ref = table.decode_rows(ids, backend="numpy")
                        out = table.decode_rows(ids, backend="zig")
                        self.assertEqual(out.shape, (2, 3, 384))
                        self.assertEqual(out.dtype, np.float32)
                        self.assertLess(float(np.max(np.abs(out - ref))), 1e-5)
                        np.testing.assert_array_equal(out, table.lookup(ids))
                        np.testing.assert_array_equal(out[0, 0], table.decode_rows(np.int64(100), backend="zig"))
                        self.assertEqual(table.decode_rows(np.empty((3, 0), dtype=np.int64)).shape, (3, 0, 384))
                    with HayatePLETable(p, preload_to_ram=True) as pinned:
                        np.testing.assert_array_equal(pinned.decode_rows(ids), ref)
                        np.testing.assert_array_equal(pinned.decode_rows(ids, backend="zig"), out)

    def test_encode_fp32_and_bf16_exact_payload_and_cosine(self):
        # Bounded uniform in the rotated domain gives enough margin for the
        # requested quality floors at 3/4 bits (not universal for Gaussian data).
        rng = np.random.default_rng(873)
        rot = rng.uniform(-2, 2, (1025, 2, 128)).astype(np.float32)
        signs_and_inverse = HayateQuantizer(seed=44).inv_mat
        x = (rot @ signs_and_inverse).reshape(-1, 256)
        floors = (0.94, 0.97, 0.985, 0.996)
        with TemporaryDirectory() as td:
            for bpw, floor in zip(BITRATES, floors):
                q = HayateQuantizer(bpw=bpw, seed=44)
                for src in (x, bf16_bits(x)):
                    with self.subTest(bpw=bpw, dtype=src.dtype):
                        # Each shard uses multiple Zig workers, and has a tail.
                        shards = (src[:513], src[513:])
                        expected = np.concatenate([numpy_payload(q, shard) for shard in shards])
                        p = Path(td) / "encode.hple"
                        with HayatePLETable.pack_from_shards(
                            p, iter(shards), total_rows=len(src), dim=src.shape[1], bpw=bpw, seed=44,
                            backend="zig",
                        ) as table:
                            payload = p.read_bytes()[table.data_offset:]
                            self.assertEqual(payload, expected.tobytes())
                            decoded = table.decode_rows(np.arange(len(src)), backend="zig")
                            target = bf16_bits_to_fp32(src) if src.dtype == np.uint16 else src
                            numerator = np.sum(decoded * target, dtype=np.float64)
                            denominator = np.linalg.norm(decoded) * np.linalg.norm(target)
                            self.assertGreaterEqual(numerator / denominator, floor)

    def test_qwen4_cpu_streaming_packer_uses_raw_bf16(self):
        x = bf16_bits(np.random.default_rng(42).standard_normal((701, 128), dtype=np.float32))
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / "tiny.safetensors").write_bytes(b"mock header" + x.tobytes())
            with patch("zord_engine.qwen4_loader.SafetensorsReader") as reader, patch.object(
                self.zig, "encode_chunk", wraps=self.zig.encode_chunk,
            ) as encode:
                reader.return_value.model_dir = root
                reader.return_value.ple_shard_manifest.return_value = [
                    (0, len(x), "tiny.safetensors", len(b"mock header"), 128, "BF16"),
                ]
                p = pack_qwen4_ple_hple(root, root / "qwen.hple", use_metal=False, verbose=False, chunk_rows=515)
            self.assertEqual(encode.call_count, 2)
            self.assertEqual(encode.call_args.args[0].dtype, np.uint16)
            with HayatePLETable(p) as table:
                expected = b"".join(numpy_payload(table.quantizer, s).tobytes() for s in (x[:515], x[515:]))
                self.assertEqual(p.read_bytes()[table.data_offset:], expected)

    def test_native_encode_deterministic_and_boundary_replay(self):
        rng = np.random.default_rng(22)
        simple = np.zeros((521, 128), dtype=np.float32)
        simple[np.arange(521), np.arange(521) % 128] = 1.0
        for bpw in BITRATES:
            q = HayateQuantizer(bpw=bpw)
            with self.subTest(bpw=bpw):
                expected = numpy_payload(q, simple)
                for src in (simple, bf16_bits(simple)):
                    for workers in (1, 4):
                        np.testing.assert_array_equal(
                            self.zig.encode_chunk(src, q, workers=workers, reference_parity=False), expected,
                        )
                u = rng.standard_normal((257, 64), dtype=np.float32)
                # Exact cancellation at the central centroid boundary in FWHT.
                at_mid = np.column_stack((u, -u)) * q.signs
                # Move ordinary rows to FP16 gain midpoints where a few FP32
                # ULPs in the reduction can change the stored scale word.
                near_scale = rng.standard_normal((257, 128), dtype=np.float32)
                rot = near_scale @ q.fwd_mat
                rms = np.sqrt((rot * rot).mean(axis=-1, keepdims=True) + 1e-12)
                z = rot / rms
                zq = q.codebook[np.searchsorted(q.midpoints, z)]
                num = (z * zq).sum(axis=-1, keepdims=True)
                den = (zq * zq).sum(axis=-1, keepdims=True) + 1e-12
                gain = (rms * (num / den)).ravel()
                lo = gain.astype(np.float16)
                hi = np.nextafter(lo, np.float16(np.inf)).astype(np.float32)
                near_scale *= ((lo + hi) * 0.5 / gain)[:, None]
                x = np.concatenate([at_mid, near_scale, simple[:2]])
                expected = numpy_payload(q, x)
                with patch.object(q, "encode_blocks", wraps=q.encode_blocks) as replay:
                    got = self.zig.encode_chunk(x, q, workers=4)
                replay.assert_called_once()
                self.assertLess(len(replay.call_args.args[0]), len(x))
                np.testing.assert_array_equal(got, expected)

    def test_pread_batch_exact_bytes_and_cold_miss_integration(self):
        rng = np.random.default_rng(125)
        gate = rng.standard_normal((8, 24, 16), dtype=np.float32)
        down = rng.standard_normal((8, 16, 12), dtype=np.float32)
        with mx.stream(mx.cpu), TemporaryDirectory() as td:
            p = pack_expert_slab(Path(td) / "experts.zmoe", gate, down, dtype="bfloat16")
            with TieredMoEBank(p, hot_expert_ids=[0], cold_lru_capacity=4) as bank:
                fd, base, stride = bank._fd, bank.data_offset, bank.expert_bytes
                pos = os.lseek(fd, 0, os.SEEK_CUR)
                ids = [6, 2, 6, 4]
                expected = b"".join(os.pread(fd, stride, base + i * stride) for i in ids)
                raw = np.empty((len(ids), stride), dtype=np.uint8)
                self.assertIs(self.zig.pread_batch(fd, base, stride, ids, out=raw, workers=3), raw)
                self.assertEqual(raw.tobytes(), expected)
                self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), pos)

                bank.prefetch_expert_ids([3])
                expected_pairs = {e: bank._pread_expert_np(e) for e in (0, 2, 3, 6)}
                with patch.object(self.zig, "pread_batch", wraps=self.zig.pread_batch) as batch:
                    got = bank._resolve_experts([0, 3, 6, 2])
                    self.assertEqual(bank.telemetry.ssd_read_count, 3)
                    self.assertEqual(bank.telemetry.bytes_read_ssd, 3 * stride)
                    self.assertEqual(bank.telemetry.prefetch_overlap_samples, 1)
                    # No more preads for an LRU-resolved selection.
                    bank._resolve_experts([6, 2])
                    # A single miss takes the Python path.
                    bank._resolve_experts([1, 2])
                batch.assert_called_once()
                self.assertEqual(batch.call_args.args[3], [6, 2])
                for e, pair in got.items():
                    for actual, ref in zip(pair, expected_pairs[e]):
                        np.testing.assert_array_equal(np.asarray(actual.view(mx.uint16)), ref)
            with TieredMoEBank(p, zig_io=False) as bank, patch.object(self.zig, "pread_batch") as batch:
                bank._resolve_experts([2, 6])
                batch.assert_not_called()

    def test_io_errors_propagate(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "truncated.hple"
            x = np.zeros((6, 128), dtype=np.float32)
            with HayatePLETable.pack_array(p, x, backend="numpy") as table:
                with self.assertRaises(IndexError):
                    table.decode_rows([6])
                with self.assertRaises(IndexError):
                    table.decode_rows([-1])
                fd = table._fd
                base, stride = table.data_offset, table.row_bytes
                os.truncate(p, base + 2 * stride - 1)
                with self.assertRaisesRegex(OSError, "short read"):
                    table.decode_rows([0, 1], backend="zig")
                with self.assertRaisesRegex(OSError, "short read"):
                    self.zig.pread_batch(fd, base, stride, [0, 1], workers=2)
                with self.assertRaises(OSError) as exc:
                    self.zig.pread_batch(fd, 2**63 - 8, stride, [1])
                self.assertEqual(exc.exception.errno, errno.EOVERFLOW)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                table.decode_rows([0], backend="zig")
            self.assertEqual(table.decode_rows([]).shape, (0, 128))

    def test_microbenchmark_synthetic(self):
        rng = np.random.default_rng(902)
        rows = bf16_bits(rng.standard_normal((4096, 128), dtype=np.float32))
        ids = rng.integers(0, len(rows), size=16)
        with TemporaryDirectory() as td:
            p = Path(td) / "bench.hple"
            with HayatePLETable.pack_array(p, rows[:256], backend="numpy") as table:
                decode = {}
                for backend in ("zig", "numpy"):
                    sample_ids = ids % 256
                    table.decode_rows(sample_ids, backend=backend)
                    samples = []
                    for _ in range(5):
                        start = time.perf_counter()
                        for _ in range(64):
                            table.decode_rows(sample_ids, backend=backend)
                        samples.append((time.perf_counter() - start) * 1e6 / 64)
                    decode[backend] = median(samples)
                q = table.quantizer
        encode = {}
        for name, run in (
            ("zig+guard", lambda: self.zig.encode_chunk(rows, q, workers=4)),
            ("numpy", lambda: numpy_payload(q, rows)),
        ):
            run()
            samples = []
            for _ in range(5):
                start = time.perf_counter()
                run()
                samples.append(time.perf_counter() - start)
            encode[name] = rows.nbytes / median(samples) / 1e9
        print(f"\nHPLE .hple decode (16 heads): Zig {decode['zig']:.1f} µs, NumPy {decode['numpy']:.1f} µs")
        print(f"HPLE encode (4096 rows, 4 Zig workers): Zig {encode['zig+guard']:.2f} GB/s, "
              f"NumPy {encode['numpy']:.2f} GB/s BF16-eq")


if __name__ == "__main__":
    unittest.main()
