//! Parallel pre-encoded k-mer cache (`SeqWordCache`).
//!
//! In multi-block clustering (`-T > 1` or `-M`), every non-redundant sequence is screened
//! against dozens to over a hundred `WordTable` blocks. Without caching, each sequence's
//! k-mers are re-encoded and re-sorted up to 100+ times (accounting for ~50% of CPU time
//! on 1M-protein runs).
//!
//! `SeqWordCache` encodes every sequence once in parallel across `T` threads into `T` flat
//! `Vec<u32>` shards (only `T + 1` heap allocations total). Each unique `(word, count)`
//! packs into a single `u32`:
//! - EST (`naa <= 12`, word < 2^24): `(word << 8) | count` (`cnt_bits = 8`, max inline 255)
//! - AA  (`naa <= 5`,  word < 2^22): `(word << 10) | count` (`cnt_bits = 10`, max inline 1023)
//! Counts exceeding the inline limit emit `(word << cnt_bits) | 0` followed by `count as u32`
//! and set the `HAS_ESCAPE` flag on that sequence's entry so the 99.99% fast path stays
//! completely branchless and directly indexable for software prefetching.
//!
//! Memory budgeting: when `budget_bytes` is `Some(b)`, the builder tracks actual `Vec`
//! capacities (metadata, shard outer vector, per-thread `raw` scratch buffers, and all
//! shard `u32` capacities) atomically *during* allocation and aborts immediately if peak
//! or final allocated capacity would exceed `b`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::cdhit_common::{Naa, Options, Sequence};

const HAS_ESCAPE_FLAG: u16 = 0x8000;

#[derive(Clone, Copy, Default)]
struct CacheMeta {
    shard_and_flags: u16,
    skip: i32,
    start: u32,
    len: u32,
}

pub struct SeqWordCache {
    shards: Vec<Vec<u32>>,
    meta: Vec<CacheMeta>,
    pub cnt_bits: u32,
}

#[derive(Clone, Copy)]
pub struct CachedWords<'a> {
    pub packed: &'a [u32],
    pub skip: i32,
    pub cnt_bits: u32,
    pub has_escape: bool,
}

#[inline]
fn count_encoded_u32s(sorted_slice: &[i32], cnt_max: u32) -> usize {
    if sorted_slice.is_empty() {
        return 0;
    }
    let mut need = 0usize;
    let mut prev = sorted_slice[0] as u32;
    let mut cnt = 1u32;
    for &w in &sorted_slice[1..] {
        let wu = w as u32;
        if wu == prev {
            cnt += 1;
        } else {
            need += if cnt <= cnt_max { 1 } else { 2 };
            prev = wu;
            cnt = 1;
        }
    }
    need + if cnt <= cnt_max { 1 } else { 2 }
}

/// Try to grow `shard` to hold at least `min_cap` elements while charging the exact
/// capacity increase against `used_u32 <= budget_u32`. Returns `false` if budget is exceeded.
#[inline]
fn try_grow_shard(
    shard: &mut Vec<u32>,
    min_cap: usize,
    used_u32: &AtomicUsize,
    budget_u32: usize,
) -> bool {
    let old_cap = shard.capacity();
    if min_cap <= old_cap {
        return true;
    }
    let min_delta = min_cap - old_cap;
    let desired_cap = old_cap.saturating_mul(2).max(64).max(min_cap);
    let desired_delta = desired_cap - old_cap;

    let mut cur = used_u32.load(Ordering::Acquire);
    let granted_delta = loop {
        let Some(rem) = budget_u32.checked_sub(cur) else {
            return false;
        };
        if rem < min_delta {
            return false;
        }
        let take = desired_delta.min(rem);
        match used_u32.compare_exchange_weak(
            cur,
            cur + take,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break take,
            Err(actual) => cur = actual,
        }
    };

    let target_cap = old_cap + granted_delta;
    shard.reserve_exact(target_cap - shard.len());

    // Account for any allocator rounding above `target_cap`.
    let actual_cap = shard.capacity();
    if actual_cap > target_cap {
        let extra = actual_cap - target_cap;
        let mut cur = used_u32.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(extra) else {
                return false;
            };
            if next > budget_u32 {
                return false;
            }
            match used_u32.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
    true
}

impl SeqWordCache {
    /// Build a `SeqWordCache` in parallel if memory limits allow; returns `None` if caching
    /// is disabled (fragment mode, extreme alphabet/word size, or tight `-M` budget).
    ///
    /// `budget_bytes`:
    /// - `None`: unlimited (`-M 0`), capped at a 4 GiB default safety ceiling.
    /// - `Some(b)`: strict byte budget enforced on both peak construction capacity (metadata,
    ///   shard outer vector, per-thread `raw` buffers, and shard `u32` capacities) and final
    ///   `allocated_bytes()`.
    pub fn build(
        sequences: &[Sequence],
        total_letter: i64,
        options: &Options,
        naa_tab: &Naa,
        threads: usize,
        budget_bytes: Option<usize>,
    ) -> Option<Self> {
        if options.frag_size != 0 || sequences.is_empty() {
            return None;
        }
        let cnt_bits: u32 = if options.is_est {
            if options.naa > 12 {
                return None;
            }
            8
        } else {
            if options.naa > 5 {
                return None;
            }
            10
        };

        let budget = match budget_bytes {
            None => 4usize * 1024 * 1024 * 1024, // 4 GiB default cap for `-M 0`
            Some(b) => b,
        };
        if budget == 0 {
            return None;
        }

        let n = sequences.len();
        let t = threads.max(1).min(n).min(256);
        let naa = options.naa as usize;
        let max_aan = sequences
            .iter()
            .map(|s| (s.size as usize).saturating_sub(naa.saturating_sub(1)))
            .max()
            .unwrap_or(0);

        let meta_bytes = n.saturating_mul(core::mem::size_of::<CacheMeta>());
        let shards_vec_bytes = t.saturating_mul(core::mem::size_of::<Vec<u32>>());
        let raw_peak_bytes = t
            .saturating_mul(max_aan)
            .saturating_mul(core::mem::size_of::<i32>());
        let fixed_peak_bytes = meta_bytes
            .saturating_add(shards_vec_bytes)
            .saturating_add(raw_peak_bytes);
        if fixed_peak_bytes > budget {
            return None;
        }

        let shard_budget_bytes = budget - fixed_peak_bytes;
        let shard_budget_u32 = shard_budget_bytes / core::mem::size_of::<u32>();

        // Fast upfront reject when the dataset's total residue count is vastly larger than
        // what could plausibly fit (avoid wasted encoding work on huge tight-`-M` runs, while
        // still allowing repetitive datasets when `budget_bytes` is explicit).
        let total_pos = total_letter.max(0) as usize;
        if budget_bytes.is_none()
            && total_pos
                .saturating_mul(core::mem::size_of::<u32>())
                .saturating_add(fixed_peak_bytes)
                > budget
        {
            return None;
        }

        let mut meta = vec![CacheMeta::default(); n];
        let fair_u32 = shard_budget_u32 / t;
        let init_cap_u32 = if budget_bytes.is_none() {
            (total_pos / t).saturating_add(1024).min(fair_u32)
        } else {
            (total_pos / t).min(fair_u32)
        };
        let mut shards: Vec<Vec<u32>> = Vec::with_capacity(t);
        let mut initial_actual_u32 = 0usize;
        for _ in 0..t {
            let v = Vec::with_capacity(init_cap_u32);
            initial_actual_u32 = initial_actual_u32.saturating_add(v.capacity());
            shards.push(v);
        }
        let actual_fixed_bytes = meta
            .capacity()
            .saturating_mul(core::mem::size_of::<CacheMeta>())
            .saturating_add(
                shards
                    .capacity()
                    .saturating_mul(core::mem::size_of::<Vec<u32>>()),
            )
            .saturating_add(raw_peak_bytes);
        if actual_fixed_bytes > budget {
            return None;
        }
        let eff_shard_budget_u32 = (budget - actual_fixed_bytes) / core::mem::size_of::<u32>();
        if initial_actual_u32 > eff_shard_budget_u32 {
            return None;
        }

        let used_u32 = AtomicUsize::new(initial_actual_u32);
        let aborted = AtomicBool::new(false);

        let is_est = options.is_est;
        let base = naa_tab.naan_array[1];
        let high_pow = naa_tab.naan_array[naa.saturating_sub(1)];
        let cnt_max = (1u32 << cnt_bits) - 1;

        let encode_one = |seq: &Sequence,
                          raw: &mut Vec<i32>,
                          shard: &mut Vec<u32>,
                          shard_idx: u16|
         -> Option<CacheMeta> {
            let len = seq.size as usize;
            if len < naa || seq.data.len() < len {
                return Some(CacheMeta {
                    shard_and_flags: shard_idx,
                    skip: 0,
                    start: 0,
                    len: 0,
                });
            }
            let seqi = &seq.data[..len];
            let aan_no = len - naa + 1;
            debug_assert!(aan_no <= raw.capacity());
            if raw.len() < aan_no {
                raw.resize(aan_no, 0);
            }
            let valid_len: usize;
            let skip: i32;

            if is_est {
                let mask: u32 = (1u32 << (2 * naa)) - 1;
                let mut code: u32 = 0;
                let mut valid_run: usize = 0;
                let mut out = 0usize;
                for &b in seqi {
                    if b < 4 {
                        code = ((code << 2) | (b as u32)) & mask;
                        valid_run += 1;
                        if valid_run >= naa {
                            unsafe { *raw.get_unchecked_mut(out) = code as i32 };
                            out += 1;
                        }
                    } else {
                        valid_run = 0;
                    }
                }
                valid_len = out;
                skip = (aan_no - out) as i32;
            } else {
                let mut code: i32 = 0;
                for k in 0..naa {
                    code = code
                        .wrapping_mul(base)
                        .wrapping_add(unsafe { *seqi.get_unchecked(k) } as i32);
                }
                unsafe { *raw.get_unchecked_mut(0) = code };
                for j in 1..aan_no {
                    let out_c = unsafe { *seqi.get_unchecked(j - 1) } as i32;
                    let in_c = unsafe { *seqi.get_unchecked(j + naa - 1) } as i32;
                    code = code
                        .wrapping_sub(out_c.wrapping_mul(high_pow))
                        .wrapping_mul(base)
                        .wrapping_add(in_c);
                    unsafe { *raw.get_unchecked_mut(j) = code };
                }
                valid_len = aan_no;
                skip = 0;
            }

            if valid_len == 0 {
                return Some(CacheMeta {
                    shard_and_flags: shard_idx,
                    skip,
                    start: shard.len() as u32,
                    len: 0,
                });
            }

            let slice = &mut raw[..valid_len];
            slice.sort_unstable();

            // Every run of `c` identical words emits 1 u32 (c <= cnt_max) or 2 u32s
            // (c > cnt_max >= 255), so emitted entries <= valid_len always. Only inspect
            // exact count and claim budget when existing shard capacity might be exceeded.
            if shard.len().saturating_add(valid_len) > shard.capacity() {
                let need = count_encoded_u32s(slice, cnt_max);
                if !try_grow_shard(shard, shard.len().saturating_add(need), &used_u32, eff_shard_budget_u32) {
                    aborted.store(true, Ordering::Relaxed);
                    return None;
                }
            }

            let start = shard.len();
            let mut has_escape = false;
            let mut prev = slice[0] as u32;
            let mut cnt = 1u32;
            for &w in &slice[1..] {
                let wu = w as u32;
                if wu == prev {
                    cnt += 1;
                } else {
                    if cnt <= cnt_max {
                        shard.push((prev << cnt_bits) | cnt);
                    } else {
                        has_escape = true;
                        shard.push(prev << cnt_bits);
                        shard.push(cnt);
                    }
                    prev = wu;
                    cnt = 1;
                }
            }
            if cnt <= cnt_max {
                shard.push((prev << cnt_bits) | cnt);
            } else {
                has_escape = true;
                shard.push(prev << cnt_bits);
                shard.push(cnt);
            }

            let end = shard.len();
            Some(CacheMeta {
                shard_and_flags: shard_idx | if has_escape { HAS_ESCAPE_FLAG } else { 0 },
                skip,
                start: start as u32,
                len: (end - start) as u32,
            })
        };

        if t == 1 {
            let mut raw = Vec::with_capacity(max_aan);
            for idx in 0..n {
                match encode_one(&sequences[idx], &mut raw, &mut shards[0], 0) {
                    Some(m) => meta[idx] = m,
                    None => return None,
                }
            }
        } else {
            struct MetaPtr(*mut CacheMeta);
            unsafe impl Send for MetaPtr {}
            unsafe impl Sync for MetaPtr {}

            let meta_ptr = MetaPtr(meta.as_mut_ptr());
            let cursor = AtomicUsize::new(0);
            let chunk_size = 64usize;

            std::thread::scope(|scope| {
                for (shard_idx, shard) in shards.iter_mut().enumerate() {
                    let cursor = &cursor;
                    let meta_ptr = &meta_ptr;
                    let aborted = &aborted;
                    let encode_one = &encode_one;
                    scope.spawn(move || {
                        let mut raw = Vec::with_capacity(max_aan);
                        loop {
                            if aborted.load(Ordering::Relaxed) {
                                break;
                            }
                            let start_i = cursor.fetch_add(chunk_size, Ordering::Relaxed);
                            if start_i >= n {
                                break;
                            }
                            let end_i = (start_i + chunk_size).min(n);
                            for idx in start_i..end_i {
                                if aborted.load(Ordering::Relaxed) {
                                    return;
                                }
                                let Some(m) = encode_one(
                                    &sequences[idx],
                                    &mut raw,
                                    shard,
                                    shard_idx as u16,
                                ) else {
                                    return;
                                };
                                unsafe {
                                    *meta_ptr.0.add(idx) = m;
                                }
                            }
                        }
                    });
                }
            });
        }

        if aborted.load(Ordering::Relaxed) {
            return None;
        }

        // Guard against any shard exceeding u32::MAX entries (would require >16 GB).
        if shards.iter().any(|s| s.len() > u32::MAX as usize) {
            return None;
        }

        let cache = SeqWordCache {
            shards,
            meta,
            cnt_bits,
        };
        // Final hard invariant check on actual allocated capacity.
        if cache.allocated_bytes() > budget {
            return None;
        }
        Some(cache)
    }

    /// Exact heap bytes currently allocated by this cache (including `Vec` capacities).
    pub fn allocated_bytes(&self) -> usize {
        let shard_bytes: usize = self
            .shards
            .iter()
            .map(|s| s.capacity().saturating_mul(core::mem::size_of::<u32>()))
            .sum();
        shard_bytes
            .saturating_add(
                self.shards
                    .capacity()
                    .saturating_mul(core::mem::size_of::<Vec<u32>>()),
            )
            .saturating_add(
                self.meta
                    .capacity()
                    .saturating_mul(core::mem::size_of::<CacheMeta>()),
            )
    }

    #[inline]
    pub fn get(&self, seq_pos: usize) -> CachedWords<'_> {
        let m = unsafe { *self.meta.get_unchecked(seq_pos) };
        let shard_idx = (m.shard_and_flags & !HAS_ESCAPE_FLAG) as usize;
        let has_escape = (m.shard_and_flags & HAS_ESCAPE_FLAG) != 0;
        let start = m.start as usize;
        let end = start + m.len as usize;
        let packed = unsafe { self.shards.get_unchecked(shard_idx).get_unchecked(start..end) };
        CachedWords {
            packed,
            skip: m.skip,
            cnt_bits: self.cnt_bits,
            has_escape,
        }
    }
}
