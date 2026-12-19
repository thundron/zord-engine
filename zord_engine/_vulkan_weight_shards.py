"""Output-axis projection shards for Vulkan's per-descriptor range limit."""
from dataclasses import replace


# Vulkan 1.1 guarantees at least 128 MiB per storage-buffer descriptor, even
# on devices with much more memory. Cap projection shards at that size so the
# same checkpoint can run on drivers with different descriptor limits.
MAX_PROJECTION_BUFFER_BYTES = 128 * 1024**2


def projection_parts(weight, limit):
    from ._vulkan_common import AffineLinear, DenseLinear, EXL3Linear

    n = weight.out_features
    if isinstance(weight, DenseLinear):
        rows = limit // (weight.words.nbytes // n)
        if rows >= n:
            yield weight
            return
        if rows <= 0:
            raise ValueError("A BF16 projection row exceeds the resident buffer size limit")
        for start in range(0, n, rows):
            end = min(start + rows, n)
            sel = slice(start, end)
            yield replace(weight, shape=(end - start, weight.in_features), words=weight.words[sel],
                          residual=None if weight.residual is None else weight.residual[sel],
                          low=None if weight.low is None else weight.low[sel])
    elif isinstance(weight, AffineLinear):
        # BF16 scales/biases are staged as FP32 into the resident dispatch.
        rows = limit // max(weight.w_q.nbytes // n, (weight.in_features // weight.group_size) * 4)
        if rows >= n:
            yield weight
            return
        if rows <= 0:
            raise ValueError("An affine projection row exceeds the resident buffer size limit")
        for start in range(0, n, rows):
            sel = slice(start, start + rows)
            yield replace(weight, w_q=weight.w_q[sel], scales=weight.scales[sel], biases=weight.biases[sel])
    elif isinstance(weight, EXL3Linear):
        # Slice the output tiles, NOT the input tiles or the trellis word axis.
        # Keep whole signed 128-wide output Hadamard blocks in each shard.
        rows = (limit // max(weight.trellis.nbytes // n, 4)) // 128 * 128
        if rows >= n and weight.suh.nbytes <= limit:
            yield weight
            return
        if rows <= 0 or weight.suh.nbytes > limit:
            raise ValueError("An EXL3 projection block exceeds the resident buffer size limit")
        for start in range(0, n, rows):
            sel = slice(start, start + rows)
            yield replace(weight, trellis=weight.trellis[:, start // 16:(start + rows) // 16],
                          svh=weight.svh[sel], out_scales=None if weight.out_scales is None else weight.out_scales[sel],
                          bias=None if weight.bias is None else weight.bias[sel])
    else:
        raise TypeError(f"Not a native projection: {type(weight).__name__}")
