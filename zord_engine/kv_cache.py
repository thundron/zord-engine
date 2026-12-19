"""MLX-resident static KV buffers, quantized pages, and causal attention.

The native codec is MLX affine Q8/Q4 (not a GGML wire format). Each token
is independently packed along its feature axis. Only the active tail page
is ever rewritten; prefix snapshots share immutable page payloads.
"""

from __future__ import annotations

from copy import copy
from operator import index
from typing import NamedTuple

import mlx.core as mx

PAGE_SIZE = 512


def validate_prefill_chunk(size: int | None) -> int | None:
    if size is None:
        return None
    n = index(size)
    if n <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    return n


def validate_kv_bits(bits: int | None) -> int | None:
    if bits is None:
        return None
    n = index(bits)
    if n not in (4, 8, 16):
        raise ValueError("kv_bits must be None, 16, 8 or 4")
    return None if n == 16 else n


def static_kv_write(buf: mx.array, new: mx.array, pos: mx.array) -> mx.array:
    """Functional equivalent of ``buf[:, :, pos:pos + S] = new``.

    This is MLX's slice update, not a concatenate/scatter over the prefix. The
    dynamic device offset and the fixed result extent make it compile-friendly;
    MLX can reuse the allocation when no snapshot still references the input.
    """
    return mx.slice_update(buf, new, pos.reshape(1), axes=(2,))


def static_kv_attention(q: mx.array, k_buf: mx.array, v_buf: mx.array, pos: mx.array,
                        *, scale: float) -> mx.array:
    """Attend over a fixed extent; padding and rolled-back rows are invisible."""
    queries = pos.reshape(1, 1) + mx.arange(q.shape[2], dtype=mx.int32)[:, None]
    visible = mx.arange(k_buf.shape[2], dtype=mx.int32)[None, :] <= queries
    return mx.fast.scaled_dot_product_attention(q, k_buf, v_buf, scale=scale, mask=visible)


class StaticKVCache:
    """Uncompressed MLX KV with chunk-rounded geometric growth and O(1) rewind.

    Physical storage has time on axis 2. ``seq_len`` is the only rollback
    cursor; the next write replaces stale slots. Logical telemetry counts live
    rows like the paged cache; ``allocated_bytes`` includes spare capacity.
    """

    def __init__(self, step_alloc: int = 256):
        self.step_alloc = index(step_alloc)
        if self.step_alloc <= 0:
            raise ValueError("step_alloc must be positive")
        self.seq_len = 0
        self.k_buf: mx.array | None = None
        self.v_buf: mx.array | None = None

    @property
    def capacity(self) -> int:
        return 0 if self.k_buf is None else self.k_buf.shape[2]

    def prepare(self, k_shape, v_shape, k_dtype, v_dtype, needed: int) -> tuple[mx.array, mx.array]:
        """Allocate/grow outside the compiled graph; copy only the live prefix."""
        needed = index(needed)
        if needed <= 0 or len(k_shape) != 4 or len(v_shape) != 4:
            raise ValueError("Static KV needs rank-four shapes and a positive capacity")
        old = self.k_buf, self.v_buf
        shapes = k_shape, v_shape
        dtypes = k_dtype, v_dtype
        for buf, shape, dtype in zip(old, shapes, dtypes):
            if buf is not None and ((buf.shape[:2], buf.shape[3], buf.dtype) !=
                                    (tuple(shape[:2]), shape[3], dtype)):
                raise ValueError("Static KV layout and dtype cannot change after allocation")
        if needed > self.capacity:
            cap = max(self.capacity * 2, ((needed + self.step_alloc - 1) // self.step_alloc) * self.step_alloc)
            buffers = []
            for previous, shape, dtype in zip(old, shapes, dtypes):
                buf = mx.zeros((*shape[:2], cap, shape[-1]), dtype=dtype)
                if previous is not None and self.seq_len:
                    buf[:, :, :self.seq_len, :] = previous[:, :, :self.seq_len, :]
                buffers.append(buf)
            self.k_buf, self.v_buf = buffers
        return self.k_buf, self.v_buf

    def append(self, k: mx.array, v: mx.array) -> None:
        if k.ndim != 4 or v.ndim != 4 or k.shape[:3] != v.shape[:3] or not k.shape[2]:
            raise ValueError("KV append needs nonempty tensors with matching batch/head/time axes")
        end = self.seq_len + k.shape[2]
        k_buf, v_buf = self.prepare(k.shape, v.shape, k.dtype, v.dtype, end)
        # Do not mutate the Python array wrapper: prefix clones share it until
        # the first write, and the previous values must remain observable there.
        pos = mx.array([self.seq_len], dtype=mx.int32)
        self.k_buf, self.v_buf = static_kv_write(k_buf, k, pos), static_kv_write(v_buf, v, pos)
        self.seq_len = end

    def update(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        self.append(k, v)
        return self.get_kv()

    def truncate(self, length: int) -> None:
        length = index(length)
        if not 0 <= length <= self.seq_len:
            raise ValueError(f"KV cache length must be in [0, {self.seq_len}]")
        self.seq_len = length

    def clone(self) -> StaticKVCache:
        return copy(self)

    def tile(self, start: int, end: int, dtype: mx.Dtype | None = None) -> tuple[mx.array, mx.array]:
        if not 0 <= start < end <= self.seq_len:
            raise ValueError("KV tile must be within the active prefix")
        k, v = self.k_buf[:, :, start:end, :], self.v_buf[:, :, start:end, :]
        return (k, v) if dtype is None else (k.astype(dtype), v.astype(dtype))

    def get_kv(self, dtype: mx.Dtype | None = None) -> tuple[mx.array, mx.array]:
        if not self.seq_len:
            raise RuntimeError("KV cache is empty")
        return self.tile(0, self.seq_len, dtype)

    @property
    def allocated_bytes(self) -> int:
        return 0 if self.k_buf is None else self.k_buf.nbytes + self.v_buf.nbytes

    def memory_bytes(self) -> int:
        return self.allocated_bytes // self.capacity * self.seq_len if self.capacity else 0

    def bf16_equivalent_bytes(self) -> int:
        if not self.capacity:
            return 0
        return 2 * (self.k_buf.size + self.v_buf.size) // self.capacity * self.seq_len


class _Layout(NamedTuple):
    width: int
    padded: int
    group: int

    @classmethod
    def for_width(cls, width: int) -> _Layout:
        group = 64 if width % 64 == 0 else 32
        return cls(width, ((width + group - 1) // group) * group, group)


class PagedKVCache:
    """Two tensors with time on axis -2, backed by fixed-size MLX pages.

    Truncation invalidates the suffix in O(1), with no requantization or device
    work. Rejected slots are inaccessible and are overwritten by the next
    append. `memory_bytes` counts active payload (including scale and bias),
    excluding any rejected rows still held for reuse.
    """

    def __init__(self, bits: int | None):
        self.bits = validate_kv_bits(bits)
        self.seq_len = 0
        self._pages: list[tuple[tuple[mx.array, ...], tuple[mx.array, ...]]] = []
        self._layouts: tuple[_Layout, _Layout] | None = None
        self._bytes_per_token = 0
        self._bf16_per_token = 0

    def clone(self) -> PagedKVCache:
        other = copy(self)
        other._pages = self._pages[: (self.seq_len + PAGE_SIZE - 1) // PAGE_SIZE]
        return other

    def truncate(self, length: int) -> None:
        length = index(length)
        if not 0 <= length <= self.seq_len:
            raise ValueError(f"KV cache length must be in [0, {self.seq_len}]")
        self.seq_len = length

    def _pack(self, x: mx.array, layout: _Layout) -> tuple[mx.array, ...]:
        if self.bits is None:
            return (mx.contiguous(x),)
        # Half-precision metadata even when the caller uses FP32 activations.
        # Preserve BF16's dynamic range for model caches; FP16 is also native.
        if x.dtype not in (mx.bfloat16, mx.float16):
            x = x.astype(mx.bfloat16)
        if layout.width != layout.padded:
            pads = [(0, 0)] * (x.ndim - 1) + [(0, layout.padded - layout.width)]
            x = mx.pad(x, pads)
        return mx.quantize(x, group_size=layout.group, bits=self.bits)

    def append(self, a: mx.array, b: mx.array) -> None:
        size = a.shape[-2]
        if not size or b.shape[-2] != size:
            raise ValueError("KV append requires two nonempty tensors of equal sequence length")
        if self.seq_len == 0:
            self._layouts = (_Layout.for_width(a.shape[-1]), _Layout.for_width(b.shape[-1]))
            self._bf16_per_token = 2 * (a.size + b.size) // size
        assert self._layouts is not None
        for start in range(0, size, PAGE_SIZE):
            # Split the incoming block before quantization (not the cached prefix).
            blocks = tuple(self._pack(x[..., start:start + PAGE_SIZE, :], layout)
                           for x, layout in zip((a, b), self._layouts))
            consumed = 0
            block_size = blocks[0][0].shape[-2]
            self._bytes_per_token = sum(x.nbytes for group in blocks for x in group) // block_size
            while consumed < block_size:
                page, pos = divmod(self.seq_len, PAGE_SIZE)
                n = min(PAGE_SIZE - pos, block_size - consumed)
                rows = tuple(tuple(x[..., consumed:consumed + n, :] for x in group) for group in blocks)
                if pos:
                    rows = tuple(tuple(mx.concatenate((old[..., :pos, :], new), axis=-2)
                                       for old, new in zip(before, after))
                                 for before, after in zip(self._pages[page], rows))
                if page == len(self._pages):
                    self._pages.append(rows)
                else:
                    self._pages[page] = rows
                self.seq_len += n
                consumed += n

    def _page(self, start: int, end: int):
        page, lo = divmod(start, PAGE_SIZE)
        count = end - start
        if not 0 <= start < end <= self.seq_len or lo + count > PAGE_SIZE:
            raise ValueError("KV tile must be within one active page")
        return tuple(tuple(x[..., lo:lo + count, :] for x in group) for group in self._pages[page])

    def _unpack(self, group, layout: _Layout, dtype: mx.Dtype) -> mx.array:
        if self.bits is None:
            return group[0].astype(dtype)
        packed, scales, biases = group
        # Match quantized_matmul's arithmetic in the activation precision.
        return mx.dequantize(packed, scales.astype(dtype), biases.astype(dtype),
                             group_size=layout.group, bits=self.bits)[..., :layout.width]

    def tile(self, start: int, end: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        assert self._layouts is not None
        return tuple(self._unpack(group, layout, dtype)
                     for group, layout in zip(self._page(start, end), self._layouts))

    def get_kv(self, dtype: mx.Dtype = mx.bfloat16) -> tuple[mx.array, mx.array]:
        if not self.seq_len:
            raise RuntimeError("KV cache is empty")
        rows = [self.tile(i, min(i + PAGE_SIZE, self.seq_len), dtype)
                for i in range(0, self.seq_len, PAGE_SIZE)]
        return tuple(mx.concatenate(group, axis=-2) for group in zip(*rows))

    def update(self, a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
        self.append(a, b)
        return self.get_kv(a.dtype)

    def memory_bytes(self) -> int:
        return self.seq_len * self._bytes_per_token

    def bf16_equivalent_bytes(self) -> int:
        return self.seq_len * self._bf16_per_token

    def _qk(self, q, k, layout):
        if layout.width != layout.padded:
            q = mx.pad(q, [(0, 0)] * (q.ndim - 1) + [(0, layout.padded - layout.width)])
        return mx.quantized_matmul(q, *k, group_size=layout.group, bits=self.bits)

    def _pv(self, probs, v, layout):
        # A partial page can have an arbitrary sequence length. Use a bounded
        # unpack for tails not aligned to Metal's non-transposed QMM tile.
        if probs.shape[-1] % 32:
            return probs @ self._unpack(v, layout, mx.float32)
        return mx.quantized_matmul(probs, *v, transpose=False, group_size=layout.group,
                                   bits=self.bits)[..., :layout.width]

    def attention(self, q: mx.array, *, scale: float) -> mx.array:
        if self.bits is None:
            return tiled_attention(q, self.seq_len, scale, lambda a, b: self.tile(a, b, q.dtype))
        assert self._layouts is not None
        kl, vl = self._layouts

        def products(start, end, grouped_q):
            k, v = self._page(start, end)
            return self._qk(grouped_q, k, kl), lambda p: self._pv(p, v, vl)

        nkv = self._pages[0][0][0].shape[1]
        return _online_attention(q, nkv, self.seq_len, scale, products)

    def latent_attention(self, q_latent: mx.array, q_rope: mx.array, *, scale: float) -> mx.array:
        """MLA with an absorbed key projection; return the weighted latent."""
        assert self.bits is not None and self._layouts is not None
        ll, rl = self._layouts
        batch, heads, size, rope_dim = q_rope.shape
        rope = q_rope.reshape(batch, 1, heads * size, rope_dim).astype(mx.float32)

        def products(start, end, grouped_q):
            latent, pe = self._page(start, end)
            latent = tuple(x[:, None] for x in latent)  # all heads share the latent
            scores = self._qk(grouped_q, latent, ll) + self._qk(rope, pe, rl)
            return scores, lambda p: self._pv(p, latent, ll)

        return _online_attention(q_latent, 1, self.seq_len, scale, products)


def tiled_attention(q: mx.array, length: int, scale: float, get_tile) -> mx.array:
    """Exact causal attention with workspace independent of prefix length."""
    if length <= PAGE_SIZE:
        k, v = get_tile(0, length)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale,
                                                    mask=None if q.shape[-2] == 1 else "causal")
    first_k, first_v = get_tile(0, PAGE_SIZE)

    def products(start, end, grouped_q):
        k, v = (first_k, first_v) if start == 0 else get_tile(start, end)
        return grouped_q @ k.astype(mx.float32).swapaxes(-1, -2), lambda p: p @ v.astype(mx.float32)

    return _online_attention(q, first_k.shape[1], length, scale, products)


def _online_attention(q, nkv, length, scale, products):
    batch, heads, size, width = q.shape
    grouped_q = q.reshape(batch, nkv, (heads // nkv) * size, width).astype(mx.float32)
    rows = (mx.arange(size) + length - size)[None, None, None, :, None]
    prev_max = prev_sum = prev_value = None
    for start in range(0, length, PAGE_SIZE):
        end = min(start + PAGE_SIZE, length)
        scores, weighted = products(start, end, grouped_q)
        scores = scores * scale
        if size > 1 and end > length - size + 1:
            scores = mx.where(mx.arange(start, end) <= rows,
                              scores.reshape(batch, nkv, heads // nkv, size, end - start),
                              -float("inf")).reshape(scores.shape)
        largest = mx.max(scores, axis=-1, keepdims=True)
        if prev_max is not None:
            largest = mx.maximum(prev_max, largest)
        # Some rows in later tiles can be entirely masked. The first tile always
        # includes their first valid key, so `largest` remains finite.
        probs = mx.exp(scores - largest)
        total = mx.sum(probs, axis=-1, keepdims=True)
        value = weighted(probs)
        if prev_max is not None:
            fade = mx.exp(prev_max - largest)
            total = total + prev_sum * fade
            value = value + prev_value * fade
        if length > PAGE_SIZE:
            # Cut the lazy graph at each tile, not after the entire prefix.
            mx.eval(largest, total, value)
        prev_max, prev_sum, prev_value = largest, total, value
    return (prev_value / prev_sum).reshape(batch, heads, size, -1).astype(q.dtype)


def media_embeddings(embed, ids, start, end, media):
    """Embed just one text chunk and scatter the overlapping media rows."""
    out = embed(mx.array(ids[start:end], dtype=mx.int32))
    for indices, features in media:
        lo, hi = indices.searchsorted((start, end))
        if lo != hi:
            out[mx.array(indices[lo:hi] - start, dtype=mx.int32)] = features[lo:hi].astype(out.dtype)
    return out
