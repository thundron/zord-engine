const QuantCodec = @import("../quant_codec.zig").QuantCodec;
const codec = @import("registry.zig").descriptor;

// HPLE0001's in-tree reader checks 128 values and one little-endian f16
// scale per block. Code widths are 32/43/48/64 bytes; 2.5b uses base-6
// triples (42 full triples and one byte for the two remaining codes).
// Geometry counts codes plus scales, not headers. A multi-block disk row
// places all codes before all scales, so geometry specifies total size,
// not an interleaved byte layout. Decode, including rotation, signs and
// codebook selection, belongs to the external-table reader.
pub const all = [_]QuantCodec{
    codec(.hple_2b, .external_table, "hple_2b", 128, 34, null),
    codec(.hple_2_5b, .external_table, "hple_2_5b", 128, 45, null),
    codec(.hple_3b, .external_table, "hple_3b", 128, 50, null),
    codec(.hple_4b, .external_table, "hple_4b", 128, 66, null),
};
