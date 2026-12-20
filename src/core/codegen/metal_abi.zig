//! Metal storage bindings use dense logical slots, leaving the original
//! inline-constant register (`buffer(8)`) at its existing ABI index.
pub const storage_slots = 12;
pub const push_index = 8;

pub fn storageIndex(slot: usize) usize {
    return slot + @as(usize, @intFromBool(slot >= push_index));
}

pub fn storageSlot(index: usize) ?usize {
    if (index == push_index or index >= storageIndex(storage_slots)) return null;
    return index - @as(usize, @intFromBool(index > push_index));
}
