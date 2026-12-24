//! AVX-512 VPOPCNTDQ + VBMI2 bit-parallel 4-mer diagonal counter (`496` bases/ZMM).
//!
//! Uses a **100% mathematically exact two-pass filter**:
//! - **Pass 1 (`eq4_ub` upper bound)**: Evaluates 496 bases per ZMM with **ZERO**
//!   cross-lane `valignq`/`vpshrdq` instructions (only `vpxord`, `vpternlogd`,
//!   `vpsrlq`, and `vpopcntq`), processing 4 stride-8 diagonals simultaneously so all 4
//!   share the same pre-shifted query registers `(lo1, hi1)` (~124 pairs/cycle!).
//!   Because `eq4_ub >= exact_eq4` bit-for-bit, `max_cnt_window(cnt_ub) >= best_sum`
//!   always; candidates below `min_required_aas` are rejected immediately with zero
//!   false negatives.
//! - **Pass 2 (fused exact `cnt + cpx`)**: Runs ONLY for candidates passing Pass 1,
//!   computing exact `cnt[d]` and `cpx[d]` in a single pass.

// SIMD kernels keep the upstream parameter lists and fixed-size lane loops.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

const CHUNK_BITS: usize = 496;
const CHUNK_BYTES: usize = 62; // 496 / 8
const REP_LEAD_PAD: usize = 64;
const REP_TRAIL_PAD: usize = 128;

#[inline]
pub fn bitplane_diag_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            if let Ok(v) = std::env::var("CDHIT_SIMD") {
                if v != "bitplane" && v != "avx512" && !v.is_empty() {
                    return false;
                }
            }
            if std::env::var("CDHIT_BITPLANE").as_deref() == Ok("0") {
                return false;
            }
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vbmi2")
                && is_x86_feature_detected!("avx512vpopcntdq")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Grow `v` to fit `v.len() + add` without exceeding `slack_bytes` beyond the exact
/// minimum required growth. Charges *actual* post-reserve capacity against `slack_bytes`
/// and returns `false` if an allocator over-provisions past the available slack.
#[inline]
fn reserve_bounded<T>(v: &mut Vec<T>, add: usize, slack_bytes: &mut usize) -> bool {
    let need_cap = v.len().saturating_add(add);
    let old_cap = v.capacity();
    if need_cap <= old_cap {
        return true;
    }
    let elem = core::mem::size_of::<T>();
    let min_add_cap = need_cap - old_cap;
    let desired_cap = old_cap.saturating_mul(2).max(need_cap);
    let extra_desired_cap = desired_cap - need_cap;
    let extra_allowed_cap = *slack_bytes / elem;
    let take_extra_cap = extra_desired_cap.min(extra_allowed_cap);
    let target_cap = old_cap + min_add_cap + take_extra_cap;
    v.reserve_exact(target_cap - v.len());
    let actual_extra_bytes = v.capacity().saturating_sub(need_cap).saturating_mul(elem);
    if actual_extra_bytes > *slack_bytes {
        *slack_bytes = 0;
        return false;
    }
    *slack_bytes -= actual_extra_bytes;
    true
}

#[inline]
fn min_growth_bytes<T>(v: &Vec<T>, add: usize) -> usize {
    let need_cap = v.len().saturating_add(add);
    if need_cap <= v.capacity() {
        0
    } else {
        (need_cap - v.capacity()).saturating_mul(core::mem::size_of::<T>())
    }
}

/// Pre-encoded representative 2-bit bitplane cache owned by `WordTable`.
#[derive(Default)]
pub struct RepBitplaneCache {
    lo: Vec<u8>,
    hi: Vec<u8>,
    val: Vec<u8>,
    off: Vec<usize>,
    val_off: Vec<usize>,
    len: Vec<usize>,
    budget_bytes: Option<usize>,
    capped: bool,
}

impl RepBitplaneCache {
    pub fn set_budget(&mut self, budget: Option<usize>) {
        self.budget_bytes = budget;
        if budget.is_some_and(|b| self.allocated_bytes() > b) {
            self.capped = true;
        }
    }

    /// Exact heap bytes currently allocated across all internal `Vec` capacities.
    pub fn allocated_bytes(&self) -> usize {
        self.lo
            .capacity()
            .saturating_add(self.hi.capacity())
            .saturating_add(self.val.capacity())
            .saturating_add(
                self.off
                    .capacity()
                    .saturating_add(self.val_off.capacity())
                    .saturating_add(self.len.capacity())
                    .saturating_mul(core::mem::size_of::<usize>()),
            )
    }

    pub fn clear(&mut self) {
        self.lo.clear();
        self.hi.clear();
        self.val.clear();
        self.off.clear();
        self.val_off.clear();
        self.len.clear();
        self.capped = false;
    }

    fn drop_buffers(&mut self) {
        self.lo = Vec::new();
        self.hi = Vec::new();
        self.val = Vec::new();
        self.off = Vec::new();
        self.val_off = Vec::new();
        self.len = Vec::new();
    }

    pub fn push_est(&mut self, iseq: &[u8]) {
        if self.capped {
            return;
        }
        let n = iseq.len();
        if n < 4 {
            if let Some(budget) = self.budget_bytes {
                let min_grow = min_growth_bytes(&self.off, 1)
                    .saturating_add(min_growth_bytes(&self.val_off, 1))
                    .saturating_add(min_growth_bytes(&self.len, 1));
                let cur = self.allocated_bytes();
                if cur.saturating_add(min_grow) > budget {
                    self.capped = true;
                    return;
                }
                let mut slack = budget - cur - min_grow;
                let ok = reserve_bounded(&mut self.off, 1, &mut slack)
                    && reserve_bounded(&mut self.val_off, 1, &mut slack)
                    && reserve_bounded(&mut self.len, 1, &mut slack);
                if !ok || self.allocated_bytes() > budget {
                    self.drop_buffers();
                    self.capped = true;
                    return;
                }
            }
            self.off.push(0);
            self.val_off.push(usize::MAX);
            self.len.push(0);
            return;
        }
        let nbytes = n.div_ceil(8);
        if let Some(budget) = self.budget_bytes {
            let has_n_est = iseq.iter().any(|&b| b >= 4);
            let add_lh = (if self.lo.is_empty() { REP_LEAD_PAD } else { 0 })
                .saturating_add(nbytes)
                .saturating_add(REP_TRAIL_PAD);
            let add_val = if has_n_est {
                (if self.val.is_empty() { REP_LEAD_PAD } else { 0 })
                    .saturating_add(nbytes)
                    .saturating_add(REP_TRAIL_PAD)
            } else {
                0
            };
            let min_grow = min_growth_bytes(&self.lo, add_lh)
                .saturating_add(min_growth_bytes(&self.hi, add_lh))
                .saturating_add(min_growth_bytes(&self.val, add_val))
                .saturating_add(min_growth_bytes(&self.off, 1))
                .saturating_add(min_growth_bytes(&self.val_off, 1))
                .saturating_add(min_growth_bytes(&self.len, 1));
            let cur = self.allocated_bytes();
            if cur.saturating_add(min_grow) > budget {
                // Out of cache budget: stop recording further reps so `get(idx)` returns
                // `None` and `simd_diag_count_est` encodes on the fly without any allocation.
                self.capped = true;
                return;
            }
            let mut slack = budget - cur - min_grow;
            let ok = reserve_bounded(&mut self.lo, add_lh, &mut slack)
                && reserve_bounded(&mut self.hi, add_lh, &mut slack)
                && (add_val == 0 || reserve_bounded(&mut self.val, add_val, &mut slack))
                && reserve_bounded(&mut self.off, 1, &mut slack)
                && reserve_bounded(&mut self.val_off, 1, &mut slack)
                && reserve_bounded(&mut self.len, 1, &mut slack);
            if !ok || self.allocated_bytes() > budget {
                self.drop_buffers();
                self.capped = true;
                return;
            }
        }
        if self.lo.is_empty() {
            self.lo.resize(REP_LEAD_PAD, 0);
            self.hi.resize(REP_LEAD_PAD, 0);
        }
        let base_off = self.lo.len();
        self.lo.resize(base_off + nbytes + REP_TRAIL_PAD, 0);
        self.hi.resize(base_off + nbytes + REP_TRAIL_PAD, 0);

        let mut has_n = false;
        let lo_dst = &mut self.lo[base_off..base_off + nbytes];
        let hi_dst = &mut self.hi[base_off..base_off + nbytes];

        let mut byte_idx = 0usize;
        let mut i = 0usize;
        while i + 8 <= n {
            let mut lb = 0u8;
            let mut hb = 0u8;
            let mut or_b = 0u8;
            for bit in 0..8 {
                let b = unsafe { *iseq.get_unchecked(i + bit) };
                or_b |= b;
                let valid = (b < 4) as u8;
                lb |= ((b & 1) & valid) << bit;
                hb |= (((b >> 1) & 1) & valid) << bit;
            }
            if or_b >= 4 {
                has_n = true;
            }
            unsafe {
                *lo_dst.get_unchecked_mut(byte_idx) = lb;
                *hi_dst.get_unchecked_mut(byte_idx) = hb;
            }
            byte_idx += 1;
            i += 8;
        }
        if i < n {
            let mut lb = 0u8;
            let mut hb = 0u8;
            for bit in 0..(n - i) {
                let b = unsafe { *iseq.get_unchecked(i + bit) };
                if b >= 4 {
                    has_n = true;
                } else {
                    lb |= (b & 1) << bit;
                    hb |= ((b >> 1) & 1) << bit;
                }
            }
            lo_dst[byte_idx] = lb;
            hi_dst[byte_idx] = hb;
        }

        let v_off = if has_n {
            if self.val.is_empty() {
                self.val.resize(REP_LEAD_PAD, 0);
            }
            let vo = self.val.len();
            self.val.resize(vo + nbytes + REP_TRAIL_PAD, 0);
            let val_dst = &mut self.val[vo..vo + nbytes];
            let mut bi = 0usize;
            let mut k = 0usize;
            while k + 8 <= n {
                let mut vb = 0u8;
                for bit in 0..8 {
                    let b = unsafe { *iseq.get_unchecked(k + bit) };
                    vb |= ((b < 4) as u8) << bit;
                }
                unsafe { *val_dst.get_unchecked_mut(bi) = vb };
                bi += 1;
                k += 8;
            }
            if k < n {
                let mut vb = 0u8;
                for bit in 0..(n - k) {
                    let b = unsafe { *iseq.get_unchecked(k + bit) };
                    vb |= ((b < 4) as u8) << bit;
                }
                val_dst[bi] = vb;
            }
            vo
        } else {
            usize::MAX
        };

        self.off.push(base_off);
        self.val_off.push(v_off);
        self.len.push(n);
    }

    #[inline]
    pub fn get(&self, rep_table_idx: usize) -> Option<RepBitplane<'_>> {
        let n = *self.len.get(rep_table_idx)?;
        if n < 4 {
            return None;
        }
        let off = self.off[rep_table_idx];
        let voff = self.val_off[rep_table_idx];
        Some(RepBitplane {
            lo: &self.lo[off..],
            hi: &self.hi[off..],
            val: if voff == usize::MAX {
                None
            } else {
                Some(&self.val[voff..])
            },
            len: n,
        })
    }
}

#[derive(Clone, Copy)]
pub struct RepBitplane<'a> {
    pub lo: &'a [u8],
    pub hi: &'a [u8],
    pub val: Option<&'a [u8]>,
    pub len: usize,
}

/// Per-worker query bitplanes (8 bit-shifted copies `r = 0..8`).
#[derive(Default)]
pub struct QueryBitplane {
    len1: usize,
    stride: usize,
    has_n: bool,
    w_ready: bool,
    lo: Vec<u8>,
    hi: Vec<u8>,
    val: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    w0: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    w1: Vec<u8>,
    raw_seq: Vec<u8>,
}

#[inline]
fn build_shifted_copies(buf: &mut [u8], stride: usize, nbytes: usize) {
    let base_ptr = buf.as_mut_ptr();
    for r in 1..8usize {
        let dst = unsafe { base_ptr.add(r * stride) };
        let mut carry = 0u8;
        let inv = 8 - r;
        for i in 0..nbytes {
            let v = unsafe { *base_ptr.add(i) };
            unsafe { *dst.add(i) = (v << r) | carry };
            carry = v >> inv;
        }
        unsafe { *dst.add(nbytes) = carry };
    }
}

impl QueryBitplane {
    pub fn prepare(&mut self, seqi: &[u8], size: i32) {
        self.w_ready = false;
        let len = size.max(0) as usize;
        self.len1 = len;
        if len < 4 {
            return;
        }
        self.raw_seq.clear();
        self.raw_seq.extend_from_slice(&seqi[..len]);

        let nq = len - 3;
        let num_chunks = nq.div_ceil(CHUNK_BITS);
        let stride = num_chunks * CHUNK_BYTES + 64;
        self.stride = stride;
        let total = 8 * stride;
        if self.lo.len() < total {
            self.lo.resize(total, 0);
            self.hi.resize(total, 0);
        }
        let nbytes = len.div_ceil(8);
        for r in 0..8 {
            let off = r * stride;
            self.lo[off + nbytes..off + stride].fill(0);
            self.hi[off + nbytes..off + stride].fill(0);
        }

        let mut has_n = false;
        let mut bi = 0usize;
        let mut i = 0usize;
        while i + 8 <= len {
            let mut lb = 0u8;
            let mut hb = 0u8;
            let mut or_b = 0u8;
            for bit in 0..8 {
                let b = unsafe { *seqi.get_unchecked(i + bit) };
                or_b |= b;
                let valid = (b < 4) as u8;
                lb |= ((b & 1) & valid) << bit;
                hb |= (((b >> 1) & 1) & valid) << bit;
            }
            if or_b >= 4 {
                has_n = true;
            }
            unsafe {
                *self.lo.get_unchecked_mut(bi) = lb;
                *self.hi.get_unchecked_mut(bi) = hb;
            }
            bi += 1;
            i += 8;
        }
        if i < len {
            let mut lb = 0u8;
            let mut hb = 0u8;
            for bit in 0..(len - i) {
                let b = unsafe { *seqi.get_unchecked(i + bit) };
                if b >= 4 {
                    has_n = true;
                } else {
                    lb |= (b & 1) << bit;
                    hb |= ((b >> 1) & 1) << bit;
                }
            }
            self.lo[bi] = lb;
            self.hi[bi] = hb;
        }
        build_shifted_copies(&mut self.lo, stride, nbytes);
        build_shifted_copies(&mut self.hi, stride, nbytes);

        self.has_n = has_n;
        if has_n {
            if self.val.len() < total {
                self.val.resize(total, 0);
            }
            for r in 0..8 {
                let off = r * stride;
                self.val[off + nbytes..off + stride].fill(0);
            }
            let mut bi = 0usize;
            let mut k = 0usize;
            while k + 8 <= len {
                let mut vb = 0u8;
                for bit in 0..8 {
                    let b = unsafe { *seqi.get_unchecked(k + bit) };
                    vb |= ((b < 4) as u8) << bit;
                }
                unsafe { *self.val.get_unchecked_mut(bi) = vb };
                bi += 1;
                k += 8;
            }
            if k < len {
                let mut vb = 0u8;
                for bit in 0..(len - k) {
                    let b = unsafe { *seqi.get_unchecked(k + bit) };
                    vb |= ((b < 4) as u8) << bit;
                }
                self.val[bi] = vb;
            }
            build_shifted_copies(&mut self.val, stride, nbytes);
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn ensure_weights(&mut self) {
        if self.w_ready || self.len1 < 4 {
            return;
        }
        self.w_ready = true;
        let nq = self.len1 - 3;
        let stride = self.stride;
        let total = 8 * stride;
        if self.w0.len() < total {
            self.w0.resize(total, 0);
            self.w1.resize(total, 0);
        }
        let nbytes = nq.div_ceil(8);
        for r in 0..8 {
            let off = r * stride;
            self.w0[off + nbytes..off + stride].fill(0);
            self.w1[off + nbytes..off + stride].fill(0);
        }

        let seqi = &self.raw_seq;
        let mut bi = 0usize;
        let mut b = 0usize;
        while b + 8 <= nq {
            let mut b0 = 0u8;
            let mut b1 = 0u8;
            for bit in 0..8 {
                let pos = b + bit;
                let c0 = unsafe { *seqi.get_unchecked(pos) };
                let c1 = unsafe { *seqi.get_unchecked(pos + 1) };
                let c2 = unsafe { *seqi.get_unchecked(pos + 2) };
                let c3 = unsafe { *seqi.get_unchecked(pos + 3) };
                let w = (c0 != c1) as u8 + (c1 != c2) as u8 + (c2 != c3) as u8;
                b0 |= (w & 1) << bit;
                b1 |= ((w >> 1) & 1) << bit;
            }
            unsafe {
                *self.w0.get_unchecked_mut(bi) = b0;
                *self.w1.get_unchecked_mut(bi) = b1;
            }
            bi += 1;
            b += 8;
        }
        if b < nq {
            let mut b0 = 0u8;
            let mut b1 = 0u8;
            for bit in 0..(nq - b) {
                let pos = b + bit;
                let c0 = unsafe { *seqi.get_unchecked(pos) };
                let c1 = unsafe { *seqi.get_unchecked(pos + 1) };
                let c2 = unsafe { *seqi.get_unchecked(pos + 2) };
                let c3 = unsafe { *seqi.get_unchecked(pos + 3) };
                let w = (c0 != c1) as u8 + (c1 != c2) as u8 + (c2 != c3) as u8;
                b0 |= (w & 1) << bit;
                b1 |= ((w >> 1) & 1) << bit;
            }
            self.w0[bi] = b0;
            self.w1[bi] = b1;
        }
        build_shifted_copies(&mut self.w0, stride, nbytes);
        build_shifted_copies(&mut self.w1, stride, nbytes);
    }
}

#[inline(always)]
#[cfg(target_arch = "x86_64")]
fn range_mask_words(bit_lo: usize, bit_hi: usize) -> [u64; 8] {
    let mut w = [0u64; 8];
    for lane in 0..8 {
        let l0 = lane * 64;
        let l1 = l0 + 64;
        if bit_hi <= l0 || bit_lo >= l1 {
            w[lane] = 0;
        } else {
            let lo = bit_lo.saturating_sub(l0);
            let hi = (bit_hi - l0).min(64);
            let len = hi - lo;
            w[lane] = if len == 64 {
                u64::MAX
            } else {
                ((1u64 << len) - 1) << lo
            };
        }
    }
    w
}

#[cfg(target_arch = "x86_64")]
const MASK_496_WORDS: [[u64; 8]; 8] = {
    let mut out = [[0u64; 8]; 8];
    let mut r = 0usize;
    while r < 8 {
        let mut lane = 0usize;
        while lane < 8 {
            let l0 = lane * 64;
            let l1 = l0 + 64;
            let bit_lo = r;
            let bit_hi = r + CHUNK_BITS;
            if bit_hi <= l0 || bit_lo >= l1 {
                out[r][lane] = 0;
            } else {
                let lo = bit_lo.saturating_sub(l0);
                let hi = if bit_hi - l0 < 64 { bit_hi - l0 } else { 64 };
                let len = hi - lo;
                out[r][lane] = if len == 64 {
                    u64::MAX
                } else {
                    ((1u64 << len) - 1) << lo
                };
            }
            lane += 1;
        }
        r += 1;
    }
    out
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitplaneOutcome {
    EarlyReject,
    Full,
    Unsupported,
}

/// Fast 4-cycle zero-`alignr`/zero-`shrdi` Pass 1 computing an exact upper bound `cnt_ub[d]`.
/// Uses stride-8 4-diagonal vectorisation on interior diagonals so 4 diagonals share the
/// exact same query `(lo1, hi1)` registers and L1-adjacent representative bytes!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
unsafe fn pass1_ub_avx512<const QN: bool, const RN: bool>(
    q: &QueryBitplane,
    rep: RepBitplane<'_>,
    len1: i32,
    len2: i32,
    o0: isize,
    span: usize,
    cnt_out: *mut u16,
) {
    use core::arch::x86_64::*;

    let v_zero = _mm512_setzero_si512();
    let top1 = _mm512_set1_epi64((1u64 << 63) as i64);
    let top2 = _mm512_set1_epi64((3u64 << 62) as i64);
    let nq = (len1 - 3) as isize;
    let nr = (len2 - 3) as isize;
    let q_lo_base = q.lo.as_ptr();
    let q_hi_base = q.hi.as_ptr();
    let q_val_base = q.val.as_ptr();
    let q_stride = q.stride;
    let r_lo_base = rep.lo.as_ptr();
    let r_hi_base = rep.hi.as_ptr();
    let r_val_base = rep.val.map_or(core::ptr::null(), |v| v.as_ptr());

    let mut mask496_v = [v_zero; 8];
    for r in 0..8 {
        mask496_v[r] = _mm512_loadu_si512(MASK_496_WORDS[r].as_ptr() as *const __m512i);
    }

    #[inline(always)]
    unsafe fn eval_ub_with_q<const RN: bool>(
        lo1: __m512i,
        hi1: __m512i,
        v1: __m512i,
        has_qn: bool,
        rlp: *const u8,
        rhp: *const u8,
        rvp: *const u8,
        mask: __m512i,
        top1: __m512i,
        top2: __m512i,
    ) -> __m512i {
        let lo2 = _mm512_loadu_si512(rlp as *const __m512i);
        let hi2 = _mm512_loadu_si512(rhp as *const __m512i);
        let u = _mm512_xor_si512(hi1, hi2);
        let mut eq1 = _mm512_ternarylogic_epi32::<0x41>(lo1, lo2, u);
        if has_qn && RN {
            let v2 = _mm512_loadu_si512(rvp as *const __m512i);
            eq1 = _mm512_ternarylogic_epi32::<0x80>(eq1, v1, v2);
        } else if has_qn {
            eq1 = _mm512_and_si512(eq1, v1);
        } else if RN {
            let v2 = _mm512_loadu_si512(rvp as *const __m512i);
            eq1 = _mm512_and_si512(eq1, v2);
        }
        // `0xE0`: a & (b | c) — zero cross-lane shuffles, 100% mathematical upper bound!
        let eq2 = _mm512_ternarylogic_epi32::<0xE0>(eq1, _mm512_srli_epi64::<1>(eq1), top1);
        let eq4_ub = _mm512_ternarylogic_epi32::<0xE0>(eq2, _mm512_srli_epi64::<2>(eq2), top2);
        _mm512_popcnt_epi64(_mm512_and_si512(eq4_ub, mask))
    }

    // Determine the interior diagonal range `[full_lo .. full_hi)` where `0 <= o <= nr - nq`
    // (so EVERY query 4-mer `0..nq` overlaps rep identically!).
    let full_lo = (-o0).max(0).min(span as isize) as usize;
    let full_hi = (nr - nq - o0 + 1).max(full_lo as isize).min(span as isize) as usize;

    // Helper for a single boundary diagonal `d_idx`
    let eval_one_diag = |d_idx: usize| {
        let o = o0 + d_idx as isize;
        let b_lo_i = (-o).max(0);
        let b_hi_i = nq.min(nr - o);
        if b_lo_i >= b_hi_i {
            *cnt_out.add(d_idx) = 0;
            return;
        }
        let b_lo = b_lo_i as usize;
        let b_hi = b_hi_i as usize;
        let r = (o & 7) as usize;
        let byte_shift = o >> 3;
        let k_lo = b_lo / CHUNK_BITS;
        let k_hi = (b_hi - 1) / CHUNK_BITS;

        let ql_r = q_lo_base.add(r * q_stride);
        let qh_r = q_hi_base.add(r * q_stride);
        let qv_r = if QN {
            q_val_base.add(r * q_stride)
        } else {
            core::ptr::null()
        };
        let rl_s = r_lo_base.offset(byte_shift);
        let rh_s = r_hi_base.offset(byte_shift);
        let rv_s = if RN {
            r_val_base.offset(byte_shift)
        } else {
            core::ptr::null()
        };

        let mut acc;
        if k_lo == k_hi {
            let off = k_lo * CHUNK_BYTES;
            let u_lo = b_lo - k_lo * CHUNK_BITS;
            let u_hi = b_hi - k_lo * CHUNK_BITS;
            let mw = range_mask_words(r + u_lo, r + u_hi);
            let m = _mm512_loadu_si512(mw.as_ptr() as *const __m512i);
            let lo1 = _mm512_loadu_si512(ql_r.add(off) as *const __m512i);
            let hi1 = _mm512_loadu_si512(qh_r.add(off) as *const __m512i);
            let v1 = if QN {
                _mm512_loadu_si512(qv_r.add(off) as *const __m512i)
            } else {
                v_zero
            };
            acc = eval_ub_with_q::<RN>(
                lo1,
                hi1,
                v1,
                QN,
                rl_s.add(off),
                rh_s.add(off),
                rv_s.add(off),
                m,
                top1,
                top2,
            );
        } else {
            let off0 = k_lo * CHUNK_BYTES;
            let u_lo0 = b_lo - k_lo * CHUNK_BITS;
            let m0 = if u_lo0 == 0 {
                mask496_v[r]
            } else {
                let mw = range_mask_words(r + u_lo0, r + CHUNK_BITS);
                _mm512_loadu_si512(mw.as_ptr() as *const __m512i)
            };
            let lo1 = _mm512_loadu_si512(ql_r.add(off0) as *const __m512i);
            let hi1 = _mm512_loadu_si512(qh_r.add(off0) as *const __m512i);
            let v1 = if QN {
                _mm512_loadu_si512(qv_r.add(off0) as *const __m512i)
            } else {
                v_zero
            };
            acc = eval_ub_with_q::<RN>(
                lo1,
                hi1,
                v1,
                QN,
                rl_s.add(off0),
                rh_s.add(off0),
                rv_s.add(off0),
                m0,
                top1,
                top2,
            );

            let m_mid = mask496_v[r];
            let mut k = k_lo + 1;
            while k < k_hi {
                let off = k * CHUNK_BYTES;
                let lo1 = _mm512_loadu_si512(ql_r.add(off) as *const __m512i);
                let hi1 = _mm512_loadu_si512(qh_r.add(off) as *const __m512i);
                let v1 = if QN {
                    _mm512_loadu_si512(qv_r.add(off) as *const __m512i)
                } else {
                    v_zero
                };
                acc = _mm512_add_epi64(
                    acc,
                    eval_ub_with_q::<RN>(
                        lo1,
                        hi1,
                        v1,
                        QN,
                        rl_s.add(off),
                        rh_s.add(off),
                        rv_s.add(off),
                        m_mid,
                        top1,
                        top2,
                    ),
                );
                k += 1;
            }

            let off_last = k_hi * CHUNK_BYTES;
            let u_hi_last = b_hi - k_hi * CHUNK_BITS;
            let m_last = if u_hi_last == CHUNK_BITS {
                m_mid
            } else {
                let mw = range_mask_words(r, r + u_hi_last);
                _mm512_loadu_si512(mw.as_ptr() as *const __m512i)
            };
            let lo1 = _mm512_loadu_si512(ql_r.add(off_last) as *const __m512i);
            let hi1 = _mm512_loadu_si512(qh_r.add(off_last) as *const __m512i);
            let v1 = if QN {
                _mm512_loadu_si512(qv_r.add(off_last) as *const __m512i)
            } else {
                v_zero
            };
            acc = _mm512_add_epi64(
                acc,
                eval_ub_with_q::<RN>(
                    lo1,
                    hi1,
                    v1,
                    QN,
                    rl_s.add(off_last),
                    rh_s.add(off_last),
                    rv_s.add(off_last),
                    m_last,
                    top1,
                    top2,
                ),
            );
        }
        *cnt_out.add(d_idx) = _mm512_reduce_add_epi64(acc) as u16;
    };

    // 1. Left boundary diagonals `0..full_lo`
    for d_idx in 0..full_lo {
        eval_one_diag(d_idx);
    }

    // 2. Full-overlap interior diagonals `full_lo..full_hi`:
    //    Precompute last-chunk mask once for each residue `r in 0..8`, and process
    //    4 stride-8 diagonals (`d, d+8, d+16, d+24`) sharing `lo1, hi1, v1`!
    if full_lo < full_hi {
        let nq_u = nq as usize;
        let k_last = (nq_u - 1) / CHUNK_BITS;
        let u_hi_last = nq_u - k_last * CHUNK_BITS;
        let mut m_last_v = [v_zero; 8];
        for r in 0..8 {
            let mw = range_mask_words(r, r + u_hi_last);
            m_last_v[r] = _mm512_loadu_si512(mw.as_ptr() as *const __m512i);
        }

        for r_off in 0..8usize {
            let mut d_idx = full_lo + r_off;
            if d_idx >= full_hi {
                break;
            }
            let r = ((o0 + d_idx as isize) & 7) as usize;
            let ql_r = q_lo_base.add(r * q_stride);
            let qh_r = q_hi_base.add(r * q_stride);
            let qv_r = if QN {
                q_val_base.add(r * q_stride)
            } else {
                core::ptr::null()
            };
            let m_mid = mask496_v[r];
            let m_end = m_last_v[r];

            // 4 stride-8 diagonals at once: `byte_shift` increments by +1 byte per diagonal!
            while d_idx + 24 < full_hi {
                let bs0 = (o0 + d_idx as isize) >> 3;
                let rl0 = r_lo_base.offset(bs0);
                let rh0 = r_hi_base.offset(bs0);
                let rv0 = if RN {
                    r_val_base.offset(bs0)
                } else {
                    core::ptr::null()
                };

                let mut a0 = v_zero;
                let mut a1 = v_zero;
                let mut a2 = v_zero;
                let mut a3 = v_zero;

                for k in 0..k_last {
                    let off = k * CHUNK_BYTES;
                    let lo1 = _mm512_loadu_si512(ql_r.add(off) as *const __m512i);
                    let hi1 = _mm512_loadu_si512(qh_r.add(off) as *const __m512i);
                    let v1 = if QN {
                        _mm512_loadu_si512(qv_r.add(off) as *const __m512i)
                    } else {
                        v_zero
                    };
                    a0 = _mm512_add_epi64(
                        a0,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off),
                            rh0.add(off),
                            rv0.add(off),
                            m_mid,
                            top1,
                            top2,
                        ),
                    );
                    a1 = _mm512_add_epi64(
                        a1,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off + 1),
                            rh0.add(off + 1),
                            rv0.add(off + 1),
                            m_mid,
                            top1,
                            top2,
                        ),
                    );
                    a2 = _mm512_add_epi64(
                        a2,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off + 2),
                            rh0.add(off + 2),
                            rv0.add(off + 2),
                            m_mid,
                            top1,
                            top2,
                        ),
                    );
                    a3 = _mm512_add_epi64(
                        a3,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off + 3),
                            rh0.add(off + 3),
                            rv0.add(off + 3),
                            m_mid,
                            top1,
                            top2,
                        ),
                    );
                }
                {
                    let off = k_last * CHUNK_BYTES;
                    let lo1 = _mm512_loadu_si512(ql_r.add(off) as *const __m512i);
                    let hi1 = _mm512_loadu_si512(qh_r.add(off) as *const __m512i);
                    let v1 = if QN {
                        _mm512_loadu_si512(qv_r.add(off) as *const __m512i)
                    } else {
                        v_zero
                    };
                    a0 = _mm512_add_epi64(
                        a0,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off),
                            rh0.add(off),
                            rv0.add(off),
                            m_end,
                            top1,
                            top2,
                        ),
                    );
                    a1 = _mm512_add_epi64(
                        a1,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off + 1),
                            rh0.add(off + 1),
                            rv0.add(off + 1),
                            m_end,
                            top1,
                            top2,
                        ),
                    );
                    a2 = _mm512_add_epi64(
                        a2,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off + 2),
                            rh0.add(off + 2),
                            rv0.add(off + 2),
                            m_end,
                            top1,
                            top2,
                        ),
                    );
                    a3 = _mm512_add_epi64(
                        a3,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off + 3),
                            rh0.add(off + 3),
                            rv0.add(off + 3),
                            m_end,
                            top1,
                            top2,
                        ),
                    );
                }

                *cnt_out.add(d_idx) = _mm512_reduce_add_epi64(a0) as u16;
                *cnt_out.add(d_idx + 8) = _mm512_reduce_add_epi64(a1) as u16;
                *cnt_out.add(d_idx + 16) = _mm512_reduce_add_epi64(a2) as u16;
                *cnt_out.add(d_idx + 24) = _mm512_reduce_add_epi64(a3) as u16;
                d_idx += 32;
            }

            while d_idx < full_hi {
                let bs0 = (o0 + d_idx as isize) >> 3;
                let rl0 = r_lo_base.offset(bs0);
                let rh0 = r_hi_base.offset(bs0);
                let rv0 = if RN {
                    r_val_base.offset(bs0)
                } else {
                    core::ptr::null()
                };
                let mut a0 = v_zero;
                for k in 0..=k_last {
                    let off = k * CHUNK_BYTES;
                    let mask = if k < k_last { m_mid } else { m_end };
                    let lo1 = _mm512_loadu_si512(ql_r.add(off) as *const __m512i);
                    let hi1 = _mm512_loadu_si512(qh_r.add(off) as *const __m512i);
                    let v1 = if QN {
                        _mm512_loadu_si512(qv_r.add(off) as *const __m512i)
                    } else {
                        v_zero
                    };
                    a0 = _mm512_add_epi64(
                        a0,
                        eval_ub_with_q::<RN>(
                            lo1,
                            hi1,
                            v1,
                            QN,
                            rl0.add(off),
                            rh0.add(off),
                            rv0.add(off),
                            mask,
                            top1,
                            top2,
                        ),
                    );
                }
                *cnt_out.add(d_idx) = _mm512_reduce_add_epi64(a0) as u16;
                d_idx += 8;
            }
        }
    }

    // 3. Right boundary diagonals `full_hi..span`
    for d_idx in full_hi..span {
        eval_one_diag(d_idx);
    }
}

/// Fused exact Pass 2 computing BOTH exact `cnt[d]` and exact `cpx[d]` in a single pass.
/// Runs only for the small fraction of candidates that pass Pass 1 (or when `min_required_aas == 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vpopcntdq")]
unsafe fn pass_exact_avx512<const QN: bool, const RN: bool>(
    q: &QueryBitplane,
    rep: RepBitplane<'_>,
    len1: i32,
    len2: i32,
    o0: isize,
    span: usize,
    cnt_out: *mut u16,
    cpx_out: *mut u16,
    use_ub_skip: bool,
) {
    use core::arch::x86_64::*;

    let v_zero = _mm512_setzero_si512();
    let nq = (len1 - 3) as isize;
    let nr = (len2 - 3) as isize;
    let q_lo_base = q.lo.as_ptr();
    let q_hi_base = q.hi.as_ptr();
    let q_val_base = q.val.as_ptr();
    let q_w0_base = q.w0.as_ptr();
    let q_w1_base = q.w1.as_ptr();
    let q_stride = q.stride;
    let r_lo_base = rep.lo.as_ptr();
    let r_hi_base = rep.hi.as_ptr();
    let r_val_base = rep.val.map_or(core::ptr::null(), |v| v.as_ptr());

    let mut mask496_v = [v_zero; 8];
    for r in 0..8 {
        mask496_v[r] = _mm512_loadu_si512(MASK_496_WORDS[r].as_ptr() as *const __m512i);
    }

    #[inline(always)]
    unsafe fn eval_chunk_exact<const QN: bool, const RN: bool>(
        qlp: *const u8,
        qhp: *const u8,
        qvp: *const u8,
        qw0p: *const u8,
        qw1p: *const u8,
        rlp: *const u8,
        rhp: *const u8,
        rvp: *const u8,
        mask: __m512i,
        v_zero: __m512i,
        acc_c: &mut __m512i,
        acc_w0: &mut __m512i,
        acc_w1: &mut __m512i,
    ) {
        let lo1 = _mm512_loadu_si512(qlp as *const __m512i);
        let hi1 = _mm512_loadu_si512(qhp as *const __m512i);
        let lo2 = _mm512_loadu_si512(rlp as *const __m512i);
        let hi2 = _mm512_loadu_si512(rhp as *const __m512i);
        let u = _mm512_xor_si512(hi1, hi2);
        let mut eq1 = _mm512_ternarylogic_epi32::<0x41>(lo1, lo2, u);
        if QN && RN {
            let v1 = _mm512_loadu_si512(qvp as *const __m512i);
            let v2 = _mm512_loadu_si512(rvp as *const __m512i);
            eq1 = _mm512_ternarylogic_epi32::<0x80>(eq1, v1, v2);
        } else if QN {
            let v1 = _mm512_loadu_si512(qvp as *const __m512i);
            eq1 = _mm512_and_si512(eq1, v1);
        } else if RN {
            let v2 = _mm512_loadu_si512(rvp as *const __m512i);
            eq1 = _mm512_and_si512(eq1, v2);
        }
        let next1 = _mm512_alignr_epi64::<1>(v_zero, eq1);
        let eq2 = _mm512_and_si512(eq1, _mm512_shrdi_epi64::<1>(eq1, next1));
        let next2 = _mm512_alignr_epi64::<1>(v_zero, eq2);
        let eq4 = _mm512_ternarylogic_epi32::<0x80>(eq2, _mm512_shrdi_epi64::<2>(eq2, next2), mask);
        let w0 = _mm512_loadu_si512(qw0p as *const __m512i);
        let w1 = _mm512_loadu_si512(qw1p as *const __m512i);
        *acc_c = _mm512_add_epi64(*acc_c, _mm512_popcnt_epi64(eq4));
        *acc_w0 = _mm512_add_epi64(*acc_w0, _mm512_popcnt_epi64(_mm512_and_si512(eq4, w0)));
        *acc_w1 = _mm512_add_epi64(*acc_w1, _mm512_popcnt_epi64(_mm512_and_si512(eq4, w1)));
    }

    for d_idx in 0..span {
        if use_ub_skip && *cnt_out.add(d_idx) == 0 {
            *cpx_out.add(d_idx) = 0;
            continue;
        }
        let o = o0 + d_idx as isize;
        let b_lo_i = (-o).max(0);
        let b_hi_i = nq.min(nr - o);
        if b_lo_i >= b_hi_i {
            *cnt_out.add(d_idx) = 0;
            *cpx_out.add(d_idx) = 0;
            continue;
        }
        let b_lo = b_lo_i as usize;
        let b_hi = b_hi_i as usize;
        let r = (o & 7) as usize;
        let byte_shift = o >> 3;
        let k_lo = b_lo / CHUNK_BITS;
        let k_hi = (b_hi - 1) / CHUNK_BITS;

        let ql_r = q_lo_base.add(r * q_stride);
        let qh_r = q_hi_base.add(r * q_stride);
        let qv_r = if QN {
            q_val_base.add(r * q_stride)
        } else {
            core::ptr::null()
        };
        let qw0_r = q_w0_base.add(r * q_stride);
        let qw1_r = q_w1_base.add(r * q_stride);
        let rl_s = r_lo_base.offset(byte_shift);
        let rh_s = r_hi_base.offset(byte_shift);
        let rv_s = if RN {
            r_val_base.offset(byte_shift)
        } else {
            core::ptr::null()
        };

        let mut acc_c = v_zero;
        let mut acc_w0 = v_zero;
        let mut acc_w1 = v_zero;

        if k_lo == k_hi {
            let off = k_lo * CHUNK_BYTES;
            let u_lo = b_lo - k_lo * CHUNK_BITS;
            let u_hi = b_hi - k_lo * CHUNK_BITS;
            let mw = range_mask_words(r + u_lo, r + u_hi);
            let m = _mm512_loadu_si512(mw.as_ptr() as *const __m512i);
            eval_chunk_exact::<QN, RN>(
                ql_r.add(off),
                qh_r.add(off),
                qv_r.add(off),
                qw0_r.add(off),
                qw1_r.add(off),
                rl_s.add(off),
                rh_s.add(off),
                rv_s.add(off),
                m,
                v_zero,
                &mut acc_c,
                &mut acc_w0,
                &mut acc_w1,
            );
        } else {
            let off0 = k_lo * CHUNK_BYTES;
            let u_lo0 = b_lo - k_lo * CHUNK_BITS;
            let m0 = if u_lo0 == 0 {
                mask496_v[r]
            } else {
                let mw = range_mask_words(r + u_lo0, r + CHUNK_BITS);
                _mm512_loadu_si512(mw.as_ptr() as *const __m512i)
            };
            eval_chunk_exact::<QN, RN>(
                ql_r.add(off0),
                qh_r.add(off0),
                qv_r.add(off0),
                qw0_r.add(off0),
                qw1_r.add(off0),
                rl_s.add(off0),
                rh_s.add(off0),
                rv_s.add(off0),
                m0,
                v_zero,
                &mut acc_c,
                &mut acc_w0,
                &mut acc_w1,
            );

            let m_mid = mask496_v[r];
            let mut k = k_lo + 1;
            while k < k_hi {
                let off = k * CHUNK_BYTES;
                eval_chunk_exact::<QN, RN>(
                    ql_r.add(off),
                    qh_r.add(off),
                    qv_r.add(off),
                    qw0_r.add(off),
                    qw1_r.add(off),
                    rl_s.add(off),
                    rh_s.add(off),
                    rv_s.add(off),
                    m_mid,
                    v_zero,
                    &mut acc_c,
                    &mut acc_w0,
                    &mut acc_w1,
                );
                k += 1;
            }

            let off_last = k_hi * CHUNK_BYTES;
            let u_hi_last = b_hi - k_hi * CHUNK_BITS;
            let m_last = if u_hi_last == CHUNK_BITS {
                m_mid
            } else {
                let mw = range_mask_words(r, r + u_hi_last);
                _mm512_loadu_si512(mw.as_ptr() as *const __m512i)
            };
            eval_chunk_exact::<QN, RN>(
                ql_r.add(off_last),
                qh_r.add(off_last),
                qv_r.add(off_last),
                qw0_r.add(off_last),
                qw1_r.add(off_last),
                rl_s.add(off_last),
                rh_s.add(off_last),
                rv_s.add(off_last),
                m_last,
                v_zero,
                &mut acc_c,
                &mut acc_w0,
                &mut acc_w1,
            );
        }

        let sc = _mm512_reduce_add_epi64(acc_c) as u32;
        let s0 = _mm512_reduce_add_epi64(acc_w0) as u32;
        let s1 = _mm512_reduce_add_epi64(acc_w1) as u32;
        *cnt_out.add(d_idx) = sc as u16;
        *cpx_out.add(d_idx) = (sc + s0 + (s1 << 1)) as u16;
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
fn max_cnt_window(cnt: &[u16], span: usize, band_width: usize) -> i32 {
    if span == 0 || band_width == 0 {
        return 0;
    }
    let w = band_width.min(span);
    let mut sum = 0i32;
    for i in 0..w {
        sum += unsafe { *cnt.get_unchecked(i) } as i32;
    }
    let mut best = sum;
    for j in w..span {
        sum +=
            unsafe { *cnt.get_unchecked(j) } as i32 - unsafe { *cnt.get_unchecked(j - w) } as i32;
        if sum > best {
            best = sum;
        }
    }
    best
}

pub fn bitplane_diag_est(
    q: &mut QueryBitplane,
    rep: RepBitplane<'_>,
    len1: i32,
    len2: i32,
    band_b: i32,
    band_e: i32,
    band_width: i32,
    min_required_aas: i32,
    cnt: &mut Vec<u16>,
    cpx: &mut Vec<u16>,
) -> BitplaneOutcome {
    #[cfg(target_arch = "x86_64")]
    {
        if !bitplane_diag_supported() {
            return BitplaneOutcome::Unsupported;
        }
        if len1 > crate::simd_diag::SIMD_DIAG_MAX_LEN1 || band_b > band_e || len1 < 4 || len2 < 4 {
            return BitplaneOutcome::Unsupported;
        }
        let span = (band_e - band_b + 1) as usize;
        if cnt.len() < span {
            cnt.resize(span, 0);
        }
        if cpx.len() < span {
            cpx.resize(span, 0);
        }
        let o0 = band_b as isize - len1 as isize + 1;
        let qn = q.has_n;
        let rn = rep.val.is_some();

        // Pass 1 (upper bound) only when caller has a non-trivial rejection threshold.
        let ran_ub = min_required_aas > 0;
        if ran_ub {
            unsafe {
                match (qn, rn) {
                    (false, false) => pass1_ub_avx512::<false, false>(
                        q,
                        rep,
                        len1,
                        len2,
                        o0,
                        span,
                        cnt.as_mut_ptr(),
                    ),
                    (true, false) => pass1_ub_avx512::<true, false>(
                        q,
                        rep,
                        len1,
                        len2,
                        o0,
                        span,
                        cnt.as_mut_ptr(),
                    ),
                    (false, true) => pass1_ub_avx512::<false, true>(
                        q,
                        rep,
                        len1,
                        len2,
                        o0,
                        span,
                        cnt.as_mut_ptr(),
                    ),
                    (true, true) => pass1_ub_avx512::<true, true>(
                        q,
                        rep,
                        len1,
                        len2,
                        o0,
                        span,
                        cnt.as_mut_ptr(),
                    ),
                }
            }
            let max_w = max_cnt_window(cnt, span, band_width.max(1) as usize);
            if max_w < min_required_aas {
                return BitplaneOutcome::EarlyReject;
            }
        }

        // Pass 2: exact fused `cnt` + `cpx`.
        q.ensure_weights();
        unsafe {
            match (qn, rn) {
                (false, false) => pass_exact_avx512::<false, false>(
                    q,
                    rep,
                    len1,
                    len2,
                    o0,
                    span,
                    cnt.as_mut_ptr(),
                    cpx.as_mut_ptr(),
                    ran_ub,
                ),
                (true, false) => pass_exact_avx512::<true, false>(
                    q,
                    rep,
                    len1,
                    len2,
                    o0,
                    span,
                    cnt.as_mut_ptr(),
                    cpx.as_mut_ptr(),
                    ran_ub,
                ),
                (false, true) => pass_exact_avx512::<false, true>(
                    q,
                    rep,
                    len1,
                    len2,
                    o0,
                    span,
                    cnt.as_mut_ptr(),
                    cpx.as_mut_ptr(),
                    ran_ub,
                ),
                (true, true) => pass_exact_avx512::<true, true>(
                    q,
                    rep,
                    len1,
                    len2,
                    o0,
                    span,
                    cnt.as_mut_ptr(),
                    cpx.as_mut_ptr(),
                    ran_ub,
                ),
            }
        }

        BitplaneOutcome::Full
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            q,
            rep,
            len1,
            len2,
            band_b,
            band_e,
            band_width,
            min_required_aas,
            cnt,
            cpx,
        );
        BitplaneOutcome::Unsupported
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn scalar_ref(seq1: &[u8], seq2: &[u8], band_b: i32, band_e: i32) -> (Vec<u16>, Vec<u16>) {
        let len1 = seq1.len() as i32;
        let len2 = seq2.len() as i32;
        let span = (band_e - band_b + 1) as usize;
        let mut cnt = vec![0u16; span];
        let mut cpx = vec![0u16; span];
        for j in 0..(len2 - 3) as usize {
            let r0 = seq2[j];
            let r1 = seq2[j + 1];
            let r2 = seq2[j + 2];
            let r3 = seq2[j + 3];
            if (r0 | r1 | r2 | r3) >= 4 {
                continue;
            }
            let i1 = len1 - 1 + j as i32;
            for b in 0..(len1 - 3) as usize {
                let d = i1 - b as i32;
                if d < band_b || d > band_e {
                    continue;
                }
                let q0 = seq1[b];
                let q1 = seq1[b + 1];
                let q2 = seq1[b + 2];
                let q3 = seq1[b + 3];
                if (q0 | q1 | q2 | q3) >= 4 {
                    continue;
                }
                if q0 == r0 && q1 == r1 && q2 == r2 && q3 == r3 {
                    let w = 1u16 + (q0 != q1) as u16 + (q1 != q2) as u16 + (q2 != q3) as u16;
                    let idx = (d - band_b) as usize;
                    cnt[idx] += 1;
                    cpx[idx] += w;
                }
            }
        }
        (cnt, cpx)
    }

    #[test]
    fn bitplane_matches_scalar_exact() {
        if !bitplane_diag_supported() {
            return;
        }
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || -> u8 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng & 0xFF) as u8
        };

        let shapes = [
            (4usize, 4usize, false, false),
            (17, 29, false, false),
            (63, 71, true, false),
            (495, 512, false, true),
            (496, 496, false, false),
            (497, 505, true, true),
            (1024, 1537, false, false),
            (1200, 1200, true, true),
            (600, 3200, false, false),
        ];

        let mut cache = RepBitplaneCache::default();
        let mut q = QueryBitplane::default();
        let mut cnt = Vec::new();
        let mut cpx = Vec::new();

        for (case_idx, &(l1, l2, qn, rn)) in shapes.iter().enumerate() {
            let mut s1 = vec![0u8; l1];
            let mut s2 = vec![0u8; l2];
            for b in &mut s1 {
                let v = next();
                *b = if qn && v % 19 == 0 { 4 } else { v & 3 };
            }
            for b in &mut s2 {
                let v = next();
                *b = if rn && v % 23 == 0 { 5 } else { v & 3 };
            }
            if l1 >= 12 && l2 >= 12 {
                s1[2..10].fill(3);
                s2[5..12].fill(3);
            }

            cache.push_est(&s2);
            let rep = cache.get(case_idx).unwrap();
            q.prepare(&s1, l1 as i32);

            let nall = (l1 + l2 - 1) as i32;
            for &(bb, be) in &[(0, nall - 1), (l1 as i32 / 3, nall - 1 - l1 as i32 / 3)] {
                if bb > be {
                    continue;
                }
                let (ref_cnt, ref_cpx) = scalar_ref(&s1, &s2, bb, be);
                let span = (be - bb + 1) as usize;
                // Test exact full mode
                let out = bitplane_diag_est(
                    &mut q, rep, l1 as i32, l2 as i32, bb, be, 20, 0, &mut cnt, &mut cpx,
                );
                assert_eq!(out, BitplaneOutcome::Full);
                assert_eq!(&cnt[..span], &ref_cnt[..], "cnt mismatch case {case_idx}");
                assert_eq!(&cpx[..span], &ref_cpx[..], "cpx mismatch case {case_idx}");

                // Test Pass 1 UB never falsely rejects a true hit!
                let true_max = max_cnt_window(&ref_cnt, span, 20);
                if true_max > 0 {
                    let out2 = bitplane_diag_est(
                        &mut q, rep, l1 as i32, l2 as i32, bb, be, 20, true_max, &mut cnt, &mut cpx,
                    );
                    assert_eq!(
                        out2,
                        BitplaneOutcome::Full,
                        "false reject on case {case_idx}!"
                    );
                    assert_eq!(&cnt[..span], &ref_cnt[..]);
                    assert_eq!(&cpx[..span], &ref_cpx[..]);
                }
            }
        }
    }
}
