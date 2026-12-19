//! Backend-neutral sequence operations shared by the decode scheduler.

pub const Output = enum {
    none, // Causal state only; no final normalization or head.
    hidden, // Final hidden state without the head.
    greedy,
    logits,
};

pub const Advance = struct { lane: usize, token: u32, output: Output = .greedy };
