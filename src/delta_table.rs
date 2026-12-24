//! Compact L2-cache-resident open-addressed word index (`SmallWordTable`) for
//! micro-chunk delta reconciliation in `do_clustering`.
//!
//! During speculative mini-batch clustering, each micro-chunk adds only a handful of
//! new representatives (typically 1..=32) to the main `WordTable`. Querying those 1..=32
//! new reps by scanning the main 16-32 MB `WordTable` with `min_rep_idx = r_before`
//! suffers thousands of random DRAM cache misses on 99.7% irrelevant buckets.
//!
//! `SmallWordTable` stores ONLY the new reps in `[r_before..r_after)` inside a compact
//! power-of-2 hash table (~256 KB, L2-resident, cleared sparsely in ~3 µs), preserving
//! strictly ascending `rep_idx` order within each word bucket so `look_counts` is 100%
//! bit-identical in both content and order to scanning the main `WordTable`.

// Query functions mirror the main word-table interface.
#![allow(clippy::too_many_arguments)]

use crate::cdhit_common::{revcomp_kmer, IndexCount, LookCounts, OK_FUNC};

const EMPTY_SLOT: u64 = 0;
const NO_NEXT: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct DeltaNode {
    index: i32,
    count: i32,
    next: u32,
}

pub struct SmallWordTable {
    /// Each non-zero slot stores `((word as u64) << 32) | (bucket_idx as u64 + 1)`.
    slots: Vec<u64>,
    used_slots: Vec<u32>,
    /// Per unique word in the delta: `(head_node, tail_node)`.
    buckets: Vec<(u32, u32)>,
    nodes: Vec<DeltaNode>,
    mask: usize,
    max_bytes: Option<usize>,
    pub rep_count: usize,
}

impl SmallWordTable {
    pub fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.next_power_of_two().max(1024);
        SmallWordTable {
            slots: vec![EMPTY_SLOT; cap],
            used_slots: Vec::with_capacity(8192),
            buckets: Vec::with_capacity(8192),
            nodes: Vec::with_capacity(16384),
            mask: cap - 1,
            max_bytes: None,
            rep_count: 0,
        }
    }

    /// Create a `SmallWordTable` whose allocated `Vec` capacity (including transient rehash
    /// peaks) never exceeds `budget`. Returns `None` if `budget` is too small for the
    /// minimum table size.
    pub fn with_budget(initial_cap: usize, max_bytes: Option<usize>) -> Option<Self> {
        let Some(budget) = max_bytes else {
            return Some(Self::new(initial_cap));
        };
        const MIN_SLOTS: usize = 1024;
        // Per-slot footprint: 8B slots + 2B used_slots (cap/2) + 4B buckets (cap/2) + 12B nodes (cap) = 26B.
        const BYTES_PER_SLOT: usize = 8 + 2 + 4 + core::mem::size_of::<DeltaNode>();
        let max_slots = (budget / BYTES_PER_SLOT).next_power_of_two() >> 1;
        let max_slots = if (budget / BYTES_PER_SLOT).is_power_of_two() {
            budget / BYTES_PER_SLOT
        } else {
            max_slots
        };
        if max_slots < MIN_SLOTS {
            return None;
        }
        let cap = initial_cap
            .next_power_of_two()
            .max(MIN_SLOTS)
            .min(max_slots);
        let half = cap / 2;
        let dt = SmallWordTable {
            slots: vec![EMPTY_SLOT; cap],
            used_slots: Vec::with_capacity(half),
            buckets: Vec::with_capacity(half),
            nodes: Vec::with_capacity(cap),
            mask: cap - 1,
            max_bytes: Some(budget),
            rep_count: 0,
        };
        if dt.allocated_bytes() > budget {
            return None;
        }
        Some(dt)
    }

    /// Exact heap bytes currently allocated across all internal `Vec` capacities.
    pub fn allocated_bytes(&self) -> usize {
        self.slots
            .capacity()
            .saturating_mul(core::mem::size_of::<u64>())
            .saturating_add(
                self.used_slots
                    .capacity()
                    .saturating_mul(core::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.buckets
                    .capacity()
                    .saturating_mul(core::mem::size_of::<(u32, u32)>()),
            )
            .saturating_add(
                self.nodes
                    .capacity()
                    .saturating_mul(core::mem::size_of::<DeltaNode>()),
            )
    }

    /// Ensure this table can absorb up to `max_words` additional unique words without
    /// exceeding `max_bytes` (including transient peak memory during `slots` rehash).
    /// Returns `false` without allocating if adding the rep would breach `max_bytes`.
    pub fn try_reserve_for_rep(&mut self, max_words: usize) -> bool {
        let Some(budget) = self.max_bytes else {
            return true;
        };
        let need_used = self.used_slots.len().saturating_add(max_words);
        let need_buckets = self.buckets.len().saturating_add(max_words);
        let need_nodes = self.nodes.len().saturating_add(max_words);
        let mut need_slots = self.slots.len();
        while need_used.saturating_mul(2) >= need_slots {
            let Some(next) = need_slots.checked_mul(2) else {
                return false;
            };
            need_slots = next;
        }

        let slots_grow = need_slots > self.slots.len();
        let final_slots_b = need_slots.saturating_mul(core::mem::size_of::<u64>());
        let final_used_b = self
            .used_slots
            .capacity()
            .max(need_used)
            .saturating_mul(core::mem::size_of::<u32>());
        let final_buckets_b = self
            .buckets
            .capacity()
            .max(need_buckets)
            .saturating_mul(core::mem::size_of::<(u32, u32)>());
        let final_nodes_b = self
            .nodes
            .capacity()
            .max(need_nodes)
            .saturating_mul(core::mem::size_of::<DeltaNode>());
        let final_total = final_slots_b
            .saturating_add(final_used_b)
            .saturating_add(final_buckets_b)
            .saturating_add(final_nodes_b);
        if final_total > budget {
            return false;
        }
        // Account for transient peak while both old and new `slots` coexist in `grow_to`.
        if slots_grow {
            let peak_rehash = self.allocated_bytes().saturating_add(final_slots_b);
            if peak_rehash > budget {
                return false;
            }
        }

        if slots_grow {
            self.grow_to(need_slots);
        }
        if need_used > self.used_slots.capacity() {
            self.used_slots
                .reserve_exact(need_used - self.used_slots.len());
        }
        if need_buckets > self.buckets.capacity() {
            self.buckets
                .reserve_exact(need_buckets - self.buckets.len());
        }
        if need_nodes > self.nodes.capacity() {
            self.nodes.reserve_exact(need_nodes - self.nodes.len());
        }
        // Release-mode capacity check in case an allocator rounds `reserve_exact` above the
        // requested capacity: shed excess capacity across all vectors (including `slots`)
        // and reject the rep cleanly.
        if self.allocated_bytes() > budget {
            self.slots.shrink_to_fit();
            self.used_slots.shrink_to_fit();
            self.buckets.shrink_to_fit();
            self.nodes.shrink_to_fit();
            return false;
        }
        true
    }

    #[inline]
    pub fn clear(&mut self) {
        if self.used_slots.len() * 4 < self.slots.len() {
            for &s in &self.used_slots {
                unsafe { *self.slots.get_unchecked_mut(s as usize) = EMPTY_SLOT };
            }
        } else {
            self.slots.fill(EMPTY_SLOT);
        }
        self.used_slots.clear();
        self.buckets.clear();
        self.nodes.clear();
        self.rep_count = 0;
    }

    #[inline(always)]
    fn hash_word(w: u32, mask: usize) -> usize {
        ((w.wrapping_mul(0x9E37_79B1)) >> 13) as usize & mask
    }

    fn grow(&mut self) {
        self.grow_to(self.slots.len() * 2);
    }

    fn grow_to(&mut self, new_cap: usize) {
        let new_mask = new_cap - 1;
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        for pos in self.used_slots.iter_mut() {
            let entry = self.slots[*pos as usize];
            let w = (entry >> 32) as u32;
            let mut h = Self::hash_word(w, new_mask);
            while new_slots[h] != EMPTY_SLOT {
                h = (h + 1) & new_mask;
            }
            new_slots[h] = entry;
            *pos = h as u32;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn push_word(&mut self, word: u32, rep_idx: i32, count: i32) {
        if (self.used_slots.len() + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let mask = self.mask;
        let key_hi = (word as u64) << 32;
        let mut h = Self::hash_word(word, mask);
        loop {
            let slot = unsafe { *self.slots.get_unchecked(h) };
            if slot == EMPTY_SLOT {
                let ni = self.nodes.len() as u32;
                self.nodes.push(DeltaNode {
                    index: rep_idx,
                    count,
                    next: NO_NEXT,
                });
                let bi = self.buckets.len() as u32;
                self.buckets.push((ni, ni));
                unsafe { *self.slots.get_unchecked_mut(h) = key_hi | (bi as u64 + 1) };
                self.used_slots.push(h as u32);
                return;
            }
            if (slot & 0xFFFF_FFFF_0000_0000) == key_hi {
                let bi = ((slot as u32) - 1) as usize;
                let ni = self.nodes.len() as u32;
                self.nodes.push(DeltaNode {
                    index: rep_idx,
                    count,
                    next: NO_NEXT,
                });
                let tail = unsafe { self.buckets.get_unchecked_mut(bi) };
                unsafe { self.nodes.get_unchecked_mut(tail.1 as usize).next = ni };
                tail.1 = ni;
                return;
            }
            h = (h + 1) & mask;
        }
    }

    pub fn add_packed(&mut self, packed: &[u32], cnt_bits: u32, rep_idx: i32) {
        let cnt_mask = (1u32 << cnt_bits) - 1;
        let mut k = 0usize;
        while k < packed.len() {
            let v = unsafe { *packed.get_unchecked(k) };
            let w = v >> cnt_bits;
            let raw_cnt = v & cnt_mask;
            let c = if raw_cnt != 0 {
                k += 1;
                raw_cnt as i32
            } else {
                let c_esc = unsafe { *packed.get_unchecked(k + 1) } as i32;
                k += 2;
                c_esc
            };
            self.push_word(w, rep_idx, c);
        }
        self.rep_count += 1;
    }

    /// Add only entries whose starting sorted k-mer index `pos` (after `skip` leading `-1`s)
    /// falls strictly below `aan_no`, matching upstream `AddWordCounts(aan_no, ...)` on a
    /// stale buffer after an early `len < min_red` return.
    pub fn add_packed_prefix(
        &mut self,
        packed: &[u32],
        cnt_bits: u32,
        skip: i32,
        aan_no: i32,
        rep_idx: i32,
    ) {
        let cnt_mask = (1u32 << cnt_bits) - 1;
        let mut pos = skip.max(0) as usize;
        let limit = aan_no.max(0) as usize;
        let mut k = 0usize;
        while k < packed.len() && pos < limit {
            let v = unsafe { *packed.get_unchecked(k) };
            let w = v >> cnt_bits;
            let raw_cnt = v & cnt_mask;
            let c = if raw_cnt != 0 {
                k += 1;
                raw_cnt as i32
            } else {
                let c_esc = unsafe { *packed.get_unchecked(k + 1) } as i32;
                k += 2;
                c_esc
            };
            self.push_word(w, rep_idx, c);
            pos += c as usize;
        }
        self.rep_count += 1;
    }

    pub fn add_dense(&mut self, words: &[i32], counts: &[u32], rep_idx: i32) {
        for (&w, &c) in words.iter().zip(counts.iter()) {
            self.push_word(w as u32, rep_idx, c as i32);
        }
        self.rep_count += 1;
    }

    pub fn add_dense_prefix(
        &mut self,
        words: &[i32],
        counts: &[u32],
        skip: i32,
        aan_no: i32,
        rep_idx: i32,
    ) {
        let mut pos = skip.max(0) as usize;
        let limit = aan_no.max(0) as usize;
        for (&w, &c) in words.iter().zip(counts.iter()) {
            if pos >= limit {
                break;
            }
            self.push_word(w as u32, rep_idx, c as i32);
            pos += c as usize;
        }
        self.rep_count += 1;
    }

    pub fn count_words_packed(
        &self,
        packed: &[u32],
        cnt_bits: u32,
        revcomp_naa: u32,
        total_valid_words: i32,
        lo_rep: i32,
        hi_rep: i32,
        look_counts: &mut LookCounts,
        direct_counts: &mut [u16],
        index_mapping: &mut [u32],
        min: i32,
    ) -> i32 {
        if self.rep_count == 0 || lo_rep >= hi_rep || packed.is_empty() {
            look_counts.size = 0;
            look_counts.items[0].count = 0;
            return OK_FUNC;
        }
        let use_u16 = total_valid_words < 65535 && direct_counts.len() >= hi_rep as usize;
        if use_u16 {
            if revcomp_naa != 0 {
                self.count_packed_u16::<true>(
                    packed,
                    cnt_bits,
                    revcomp_naa,
                    total_valid_words,
                    lo_rep,
                    hi_rep,
                    look_counts,
                    direct_counts,
                    min,
                )
            } else {
                self.count_packed_u16::<false>(
                    packed,
                    cnt_bits,
                    0,
                    total_valid_words,
                    lo_rep,
                    hi_rep,
                    look_counts,
                    direct_counts,
                    min,
                )
            }
        } else {
            self.count_packed_u32(
                packed,
                cnt_bits,
                revcomp_naa,
                total_valid_words,
                lo_rep,
                hi_rep,
                look_counts,
                index_mapping,
                min,
            )
        }
    }

    #[inline]
    fn count_packed_u16<const REVCOMP: bool>(
        &self,
        packed: &[u32],
        cnt_bits: u32,
        revcomp_naa: u32,
        total_valid_words: i32,
        lo_rep: i32,
        hi_rep: i32,
        look_counts: &mut LookCounts,
        direct_counts: &mut [u16],
        min: i32,
    ) -> i32 {
        let slots_p = self.slots.as_ptr();
        let buckets_p = self.buckets.as_ptr();
        let nodes_p = self.nodes.as_ptr();
        let items_p = look_counts.items.as_mut_ptr();
        let cnt_p = direct_counts.as_mut_ptr();
        let mask = self.mask;
        let cnt_mask = (1u32 << cnt_bits) - 1;
        let mut size = 0usize;
        let mut rem_words = total_valid_words;

        for &v in packed {
            let mut w = v >> cnt_bits;
            if REVCOMP {
                w = revcomp_kmer(w, revcomp_naa);
            }
            let j1 = (v & cnt_mask) as i32;
            let rem = rem_words;
            rem_words -= j1;

            let key_hi = (w as u64) << 32;
            let mut h = Self::hash_word(w, mask);
            loop {
                let slot = unsafe { *slots_p.add(h) };
                if slot == EMPTY_SLOT {
                    break;
                }
                if (slot & 0xFFFF_FFFF_0000_0000) == key_hi {
                    let bi = ((slot as u32) - 1) as usize;
                    let mut ni = unsafe { (*buckets_p.add(bi)).0 };
                    while ni != NO_NEXT {
                        let node = unsafe { *nodes_p.add(ni as usize) };
                        if node.index >= hi_rep {
                            break;
                        }
                        if node.index >= lo_rep {
                            let c = if node.count < j1 { node.count } else { j1 };
                            let cp = unsafe { cnt_p.add(node.index as usize) };
                            let old = unsafe { *cp };
                            if old == 0 {
                                if rem >= min {
                                    unsafe { *items_p.add(size) = IndexCount::new(node.index, 0) };
                                    size += 1;
                                    unsafe { *cp = c as u16 };
                                }
                            } else {
                                unsafe { *cp = old + c as u16 };
                            }
                        }
                        ni = node.next;
                    }
                    break;
                }
                h = (h + 1) & mask;
            }
        }

        let mut kept = 0usize;
        for j in 0..size {
            let index = unsafe { (*items_p.add(j)).index };
            let cp = unsafe { cnt_p.add(index as usize) };
            let count = unsafe { *cp } as i32;
            unsafe { *cp = 0 };
            if count >= min {
                unsafe { *items_p.add(kept) = IndexCount::new(index, count) };
                kept += 1;
            }
        }
        look_counts.size = kept;
        look_counts.items[kept].count = 0;
        OK_FUNC
    }

    #[inline]
    fn count_packed_u32(
        &self,
        packed: &[u32],
        cnt_bits: u32,
        revcomp_naa: u32,
        total_valid_words: i32,
        lo_rep: i32,
        hi_rep: i32,
        look_counts: &mut LookCounts,
        index_mapping: &mut [u32],
        min: i32,
    ) -> i32 {
        let slots_p = self.slots.as_ptr();
        let buckets_p = self.buckets.as_ptr();
        let nodes_p = self.nodes.as_ptr();
        let items_p = look_counts.items.as_mut_ptr();
        let cnt_p = index_mapping.as_mut_ptr();
        let mask = self.mask;
        let cnt_mask = (1u32 << cnt_bits) - 1;
        let mut size = 0usize;
        let mut rem_words = total_valid_words;

        for &v in packed {
            let mut w = v >> cnt_bits;
            if revcomp_naa != 0 {
                w = revcomp_kmer(w, revcomp_naa);
            }
            let j1 = (v & cnt_mask) as i32;
            let rem = rem_words;
            rem_words -= j1;

            let key_hi = (w as u64) << 32;
            let mut h = Self::hash_word(w, mask);
            loop {
                let slot = unsafe { *slots_p.add(h) };
                if slot == EMPTY_SLOT {
                    break;
                }
                if (slot & 0xFFFF_FFFF_0000_0000) == key_hi {
                    let bi = ((slot as u32) - 1) as usize;
                    let mut ni = unsafe { (*buckets_p.add(bi)).0 };
                    while ni != NO_NEXT {
                        let node = unsafe { *nodes_p.add(ni as usize) };
                        if node.index >= hi_rep {
                            break;
                        }
                        if node.index >= lo_rep {
                            let c = if node.count < j1 { node.count } else { j1 };
                            let cp = unsafe { cnt_p.add(node.index as usize) };
                            let old = unsafe { *cp };
                            if old == 0 {
                                if rem >= min {
                                    unsafe { *items_p.add(size) = IndexCount::new(node.index, 0) };
                                    size += 1;
                                    unsafe { *cp = c as u32 };
                                }
                            } else {
                                unsafe { *cp = old + c as u32 };
                            }
                        }
                        ni = node.next;
                    }
                    break;
                }
                h = (h + 1) & mask;
            }
        }

        let mut kept = 0usize;
        for j in 0..size {
            let index = unsafe { (*items_p.add(j)).index };
            let cp = unsafe { cnt_p.add(index as usize) };
            let count = unsafe { *cp } as i32;
            unsafe { *cp = 0 };
            if count >= min {
                unsafe { *items_p.add(kept) = IndexCount::new(index, count) };
                kept += 1;
            }
        }
        look_counts.size = kept;
        look_counts.items[kept].count = 0;
        OK_FUNC
    }

    pub fn count_words_dense(
        &self,
        words: &[i32],
        counts: &[u32],
        total_valid_words: i32,
        lo_rep: i32,
        hi_rep: i32,
        look_counts: &mut LookCounts,
        direct_counts: &mut [u16],
        index_mapping: &mut [u32],
        min: i32,
    ) -> i32 {
        if self.rep_count == 0 || lo_rep >= hi_rep || words.is_empty() {
            look_counts.size = 0;
            look_counts.items[0].count = 0;
            return OK_FUNC;
        }
        let use_u16 = total_valid_words < 65535 && direct_counts.len() >= hi_rep as usize;
        let slots_p = self.slots.as_ptr();
        let buckets_p = self.buckets.as_ptr();
        let nodes_p = self.nodes.as_ptr();
        let items_p = look_counts.items.as_mut_ptr();
        let mask = self.mask;
        let mut size = 0usize;
        let mut rem_words = total_valid_words;

        if use_u16 {
            let cnt_p = direct_counts.as_mut_ptr();
            for (&w_i, &c_u) in words.iter().zip(counts.iter()) {
                let w = w_i as u32;
                let j1 = c_u as i32;
                let rem = rem_words;
                rem_words -= j1;
                let key_hi = (w as u64) << 32;
                let mut h = Self::hash_word(w, mask);
                loop {
                    let slot = unsafe { *slots_p.add(h) };
                    if slot == EMPTY_SLOT {
                        break;
                    }
                    if (slot & 0xFFFF_FFFF_0000_0000) == key_hi {
                        let bi = ((slot as u32) - 1) as usize;
                        let mut ni = unsafe { (*buckets_p.add(bi)).0 };
                        while ni != NO_NEXT {
                            let node = unsafe { *nodes_p.add(ni as usize) };
                            if node.index >= hi_rep {
                                break;
                            }
                            if node.index >= lo_rep {
                                let c = if node.count < j1 { node.count } else { j1 };
                                let cp = unsafe { cnt_p.add(node.index as usize) };
                                let old = unsafe { *cp };
                                if old == 0 {
                                    if rem >= min {
                                        unsafe {
                                            *items_p.add(size) = IndexCount::new(node.index, 0)
                                        };
                                        size += 1;
                                        unsafe { *cp = c as u16 };
                                    }
                                } else {
                                    unsafe { *cp = old + c as u16 };
                                }
                            }
                            ni = node.next;
                        }
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
            let mut kept = 0usize;
            for j in 0..size {
                let index = unsafe { (*items_p.add(j)).index };
                let cp = unsafe { cnt_p.add(index as usize) };
                let count = unsafe { *cp } as i32;
                unsafe { *cp = 0 };
                if count >= min {
                    unsafe { *items_p.add(kept) = IndexCount::new(index, count) };
                    kept += 1;
                }
            }
            look_counts.size = kept;
            look_counts.items[kept].count = 0;
            OK_FUNC
        } else {
            let cnt_p = index_mapping.as_mut_ptr();
            for (&w_i, &c_u) in words.iter().zip(counts.iter()) {
                let w = w_i as u32;
                let j1 = c_u as i32;
                let rem = rem_words;
                rem_words -= j1;
                let key_hi = (w as u64) << 32;
                let mut h = Self::hash_word(w, mask);
                loop {
                    let slot = unsafe { *slots_p.add(h) };
                    if slot == EMPTY_SLOT {
                        break;
                    }
                    if (slot & 0xFFFF_FFFF_0000_0000) == key_hi {
                        let bi = ((slot as u32) - 1) as usize;
                        let mut ni = unsafe { (*buckets_p.add(bi)).0 };
                        while ni != NO_NEXT {
                            let node = unsafe { *nodes_p.add(ni as usize) };
                            if node.index >= hi_rep {
                                break;
                            }
                            if node.index >= lo_rep {
                                let c = if node.count < j1 { node.count } else { j1 };
                                let cp = unsafe { cnt_p.add(node.index as usize) };
                                let old = unsafe { *cp };
                                if old == 0 {
                                    if rem >= min {
                                        unsafe {
                                            *items_p.add(size) = IndexCount::new(node.index, 0)
                                        };
                                        size += 1;
                                        unsafe { *cp = c as u32 };
                                    }
                                } else {
                                    unsafe { *cp = old + c as u32 };
                                }
                            }
                            ni = node.next;
                        }
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
            let mut kept = 0usize;
            for j in 0..size {
                let index = unsafe { (*items_p.add(j)).index };
                let cp = unsafe { cnt_p.add(index as usize) };
                let count = unsafe { *cp } as i32;
                unsafe { *cp = 0 };
                if count >= min {
                    unsafe { *items_p.add(kept) = IndexCount::new(index, count) };
                    kept += 1;
                }
            }
            look_counts.size = kept;
            look_counts.items[kept].count = 0;
            OK_FUNC
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_reserve_shrinks_slots_and_aux_when_post_alloc_exceeds_budget() {
        let budget = 64 * 1024;
        let mut dt = SmallWordTable::with_budget(1024, Some(budget))
            .expect("64 KiB should fit minimum SmallWordTable");
        assert!(dt.allocated_bytes() <= budget);

        // Simulate allocator over-provisioning `slots` capacity past `slots.len()`,
        // pushing `allocated_bytes()` above `budget` while `slots.len()` stays within
        // the pre-check estimate.
        dt.slots.reserve_exact(16384);
        assert!(
            dt.allocated_bytes() > budget,
            "test setup must exceed budget via excess slots capacity"
        );

        assert!(
            !dt.try_reserve_for_rep(16),
            "post-allocation guard must reject when allocated_bytes() > budget"
        );
        assert!(
            dt.allocated_bytes() <= budget,
            "slots.shrink_to_fit() + aux shrink must restore allocated_bytes() <= budget (got {} > {})",
            dt.allocated_bytes(),
            budget
        );
    }
}
