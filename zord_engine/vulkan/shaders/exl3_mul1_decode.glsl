// Inverse tensor-core fragment permutation, locating the circular 16-bit
// trellis state ending at this element (MSB first in each uint32 word).
uint exl3_start(uint r, uint c, uint words) {
    uint i = ((c % 8u) * 4u + (r % 8u) / 2u) * 8u
             + (r % 2u) + (r / 8u) * 2u + (c / 8u) * 4u;
    uint end = (i + 1u) * (words / 4u) / 2u;
    return (end + words * 32u - 16u) % (words * 32u);
}

float exl3_decode(uint a, uint b, uint shift) {
    uint code = shift <= 16u ? a >> (16u - shift) : (a << (shift - 16u)) | (b >> (48u - shift));
    uint x = (code & 65535u) * 0x83DCD12Du;
    uint sum = (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + (x >> 24u);
    // Exact half FMA: 0x1eee = 1774 * 2^-18, 0xc931 = -1329 * 2^-7.
    // Round the integer numerator to 11 significant bits, ties to even.
    int num = int(1024u + sum) * 1774 - 1329 * 2048;
    uint mag = uint(abs(num));
    uint rounding = uint(max(findMSB(mag) - 10, 0));
    uint step = 1u << rounding;
    uint q = mag >> rounding;
    uint rem = mag & (step - 1u);
    if (rem * 2u > step || (rem * 2u == step && (q & 1u) != 0u)) q++;
    return (num < 0 ? -float(q << rounding) : float(q << rounding)) * (1.0 / 262144.0);
}
