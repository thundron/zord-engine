//! Pinned Nano-EXL3 greedy coding oracle: upstream EXL3, 64 generated tokens,
//! with a final newline on the prompt and no chat template.

pub const coding_prompt = "Refactor this Python function to add type hints and preserve exact behavior:\n" ++
    "def fibonacci_cache(n):\n" ++
    "    memo = {0: 0, 1: 1}\n" ++
    "    for i in range(2, n + 1):\n" ++
    "        memo[i] = memo[i - 1] + memo[i - 2]\n" ++
    "    return memo[n]\n";
pub const prompt_ids = [_]u32{
    3812,  5444, 411,   12654, 709,  310,  884, 913,   29642, 321, 20480, 4581, 7465, 25,
    198,   727,  73111, 11198, 1393, 1590, 198, 262,   20781, 283, 313,   15,   25,   220,
    15,    11,   220,   16,    25,   220,  16,  92,    198,   262, 364,   585,  303,  2020,
    7,     17,   11,    307,   478,  220,  16,  1590,  198,   285, 20781, 957,  60,   283,
    20781, 957,  471,   220,   16,   60,   478, 20781, 957,   471, 220,   17,   60,   198,
    262,   460,  20781, 7426,  60,   198,
};
pub const expected_ids = [_]u32{
    727, 73111, 11198, 1393, 25,  514, 8,   1411, 514,   25,   198, 262, 20781, 283, 313,
    15,  25,    220,   15,   11,  220, 16,  25,   220,   16,   92,  198, 262,   364, 585,
    303, 2020,  7,     17,   11,  307, 478, 220,  16,    1590, 198, 285, 20781, 957, 60,
    283, 20781, 957,   471,  220, 16,  60,  478,  20781, 957,  471, 220, 17,    60,  198,
    262, 460,   20781, 7426,
};
