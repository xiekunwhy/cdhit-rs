//! Multi-ISA vectorised diagonal k-mer counter (`AVX-512`, `AVX2`, `ARM NEON`)
//! with pre-encoded representative caches stored on `WordTable`.
//!
//! Produces the exact same per-diagonal `(cnt, cpx)` counters as the scalar
//! scatter loops in `diag_test_aapn` (protein 2-mers) and `diag_test_aapn_est`
//! (nucleotide 4-mers), while eliminating:
//! - per-candidate re-encoding and sentinel clearing of the representative;
//! - out-of-bounds sentinel comparisons via binary-searched query position clamping;
//! - per-position `qc == 0xFF` branching (by splitting `TTTT` into group 0);
//! - fallback to scalar on AVX2-only x86_64 and ARM NEON hosts.

// Vector kernels keep the scalar implementation's parameter lists.
#![allow(clippy::too_many_arguments)]

/// Longest query the `u16` accumulators can take: `cpx` adds up to 4 per matching position.
pub const SIMD_DIAG_MAX_LEN1: i32 = 16383;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SimdBackend {
    None,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

fn detect_backend() -> SimdBackend {
    use std::sync::OnceLock;
    static BACKEND: OnceLock<SimdBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if let Ok(v) = std::env::var("CDHIT_SIMD") {
                match v.as_str() {
                    "none" | "scalar" => return SimdBackend::None,
                    "avx2" if is_x86_feature_detected!("avx2") => return SimdBackend::Avx2,
                    "avx512"
                        if is_x86_feature_detected!("avx512f")
                            && is_x86_feature_detected!("avx512bw") =>
                    {
                        return SimdBackend::Avx512;
                    }
                    _ => {}
                }
            }
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                return SimdBackend::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return SimdBackend::Avx2;
            }
            SimdBackend::None
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::env::var("CDHIT_SIMD").as_deref() == Ok("none") {
                return SimdBackend::None;
            }
            SimdBackend::Neon
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            SimdBackend::None
        }
    })
}

pub fn simd_diag_supported() -> bool {
    detect_backend() != SimdBackend::None
}

/// Padding sentinels placed before the first and after every cached EST representative
/// so SIMD chunks (`max_nt * lanes <= 1024`) can read across boundaries with zero copies.
const EST_PAD: usize = 1024;

/// Pre-encoded representative k-mer cache owned by `WordTable`.
///
/// Each representative pushed to `WordTable` is encoded once:
/// - EST: 4-mer bytes in `est_a` (skipped `N`/mask positions marked `0xFF`, flanked by
///   `EST_PAD` bytes of `0xFF`), plus an optional `est_b` slice (marked `0x00`, flanked by
///   `EST_PAD` bytes of `0x00`) **only** when the representative contains at least one
///   skipped 4-mer.
/// - Protein: 2-mer `u16` codes in `aa_2mer`.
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

#[derive(Default)]
pub struct RepDiagCache {
    bp: crate::bitplane_diag::RepBitplaneCache,
    est_a: Vec<u8>,
    est_b: Vec<u8>,
    est_a_off: Vec<usize>,
    est_b_off: Vec<usize>,
    est_nr: Vec<usize>,

    aa_2mer: Vec<u16>,
    aa_off: Vec<usize>,
    aa_nr: Vec<usize>,

    budget_bytes: Option<usize>,
    capped: bool,
}

impl RepDiagCache {
    /// Enforce a strict `Vec` capacity ceiling on representative diagonal caches (`None` = unlimited).
    pub fn set_budget(&mut self, budget: Option<usize>) {
        self.budget_bytes = budget;
        self.bp.set_budget(budget);
        if budget.is_some_and(|b| self.allocated_bytes() > b) {
            self.capped = true;
        }
    }

    /// Exact heap bytes currently allocated across all internal `Vec` capacities.
    pub fn allocated_bytes(&self) -> usize {
        self.bp
            .allocated_bytes()
            .saturating_add(self.est_a.capacity())
            .saturating_add(self.est_b.capacity())
            .saturating_add(
                self.est_a_off
                    .capacity()
                    .saturating_add(self.est_b_off.capacity())
                    .saturating_add(self.est_nr.capacity())
                    .saturating_add(self.aa_off.capacity())
                    .saturating_add(self.aa_nr.capacity())
                    .saturating_mul(core::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.aa_2mer
                    .capacity()
                    .saturating_mul(core::mem::size_of::<u16>()),
            )
    }

    pub fn clear(&mut self) {
        self.bp.clear();
        self.est_a.clear();
        self.est_b.clear();
        self.est_a_off.clear();
        self.est_b_off.clear();
        self.est_nr.clear();
        self.aa_2mer.clear();
        self.aa_off.clear();
        self.aa_nr.clear();
        self.capped = false;
    }

    fn drop_est_buffers(&mut self) {
        self.est_a = Vec::new();
        self.est_b = Vec::new();
        self.est_a_off = Vec::new();
        self.est_b_off = Vec::new();
        self.est_nr = Vec::new();
    }

    pub fn push_est(&mut self, iseq: &[u8], use_bitplane: bool) {
        if use_bitplane && crate::bitplane_diag::bitplane_diag_supported() {
            self.bp.push_est(iseq);
            return;
        }
        if self.capped {
            return;
        }
        let len = iseq.len();
        if len < 4 {
            if let Some(budget) = self.budget_bytes {
                let min_grow = min_growth_bytes(&self.est_a_off, 1)
                    .saturating_add(min_growth_bytes(&self.est_b_off, 1))
                    .saturating_add(min_growth_bytes(&self.est_nr, 1));
                let cur = self.allocated_bytes();
                if cur.saturating_add(min_grow) > budget {
                    self.capped = true;
                    return;
                }
                let mut slack = budget - cur - min_grow;
                let ok = reserve_bounded(&mut self.est_a_off, 1, &mut slack)
                    && reserve_bounded(&mut self.est_b_off, 1, &mut slack)
                    && reserve_bounded(&mut self.est_nr, 1, &mut slack);
                if !ok || self.allocated_bytes() > budget {
                    self.drop_est_buffers();
                    self.capped = true;
                    return;
                }
            }
            self.est_a_off.push(usize::MAX);
            self.est_b_off.push(usize::MAX);
            self.est_nr.push(0);
            return;
        }
        let nr = len - 3;
        if let Some(budget) = self.budget_bytes {
            let has_skip = iseq.iter().any(|&b| b >= 4);
            let add_a = (if self.est_a.is_empty() { EST_PAD } else { 0 })
                .saturating_add(nr)
                .saturating_add(EST_PAD);
            let add_b = if has_skip {
                (if self.est_b.is_empty() { EST_PAD } else { 0 })
                    .saturating_add(nr)
                    .saturating_add(EST_PAD)
            } else {
                0
            };
            let min_grow = min_growth_bytes(&self.est_a, add_a)
                .saturating_add(min_growth_bytes(&self.est_b, add_b))
                .saturating_add(min_growth_bytes(&self.est_a_off, 1))
                .saturating_add(min_growth_bytes(&self.est_b_off, 1))
                .saturating_add(min_growth_bytes(&self.est_nr, 1));
            let cur = self.allocated_bytes();
            if cur.saturating_add(min_grow) > budget {
                self.capped = true;
                return;
            }
            let mut slack = budget - cur - min_grow;
            let ok = reserve_bounded(&mut self.est_a, add_a, &mut slack)
                && (add_b == 0 || reserve_bounded(&mut self.est_b, add_b, &mut slack))
                && reserve_bounded(&mut self.est_a_off, 1, &mut slack)
                && reserve_bounded(&mut self.est_b_off, 1, &mut slack)
                && reserve_bounded(&mut self.est_nr, 1, &mut slack);
            if !ok || self.allocated_bytes() > budget {
                self.drop_est_buffers();
                self.capped = true;
                return;
            }
        }
        if self.est_a.is_empty() {
            self.est_a.resize(EST_PAD, 0xFF);
        }
        let a_off = self.est_a.len();
        self.est_a.reserve(nr + EST_PAD);
        let mut has_skip = false;
        let mut code = 0u8;
        let mut valid_run = 0usize;
        for &b in iseq {
            if b < 4 {
                code = (code << 2) | b;
                valid_run += 1;
                if valid_run >= 4 {
                    self.est_a.push(code);
                }
            } else {
                valid_run = 0;
                has_skip = true;
            }
        }
        if has_skip {
            self.est_a.truncate(a_off);
            if self.est_b.is_empty() {
                self.est_b.resize(EST_PAD, 0x00);
            }
            let b_off = self.est_b.len();
            self.est_b.reserve(nr + EST_PAD);
            for j in 0..nr {
                let c0 = unsafe { *iseq.get_unchecked(j) };
                let c1 = unsafe { *iseq.get_unchecked(j + 1) };
                let c2 = unsafe { *iseq.get_unchecked(j + 2) };
                let c3 = unsafe { *iseq.get_unchecked(j + 3) };
                if (c0 | c1 | c2 | c3) >= 4 {
                    self.est_a.push(0xFF);
                    self.est_b.push(0x00);
                } else {
                    let c = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                    self.est_a.push(c);
                    self.est_b.push(c);
                }
            }
            self.est_a.resize(a_off + nr + EST_PAD, 0xFF);
            self.est_b.resize(b_off + nr + EST_PAD, 0x00);
            self.est_a_off.push(a_off);
            self.est_b_off.push(b_off);
            self.est_nr.push(nr);
        } else {
            debug_assert_eq!(self.est_a.len() - a_off, nr);
            self.est_a.resize(a_off + nr + EST_PAD, 0xFF);
            self.est_a_off.push(a_off);
            self.est_b_off.push(usize::MAX);
            self.est_nr.push(nr);
        }
    }

    pub fn push_aa(&mut self, iseq: &[u8], naa1: i32) {
        let len = iseq.len();
        if len < 2 {
            self.aa_off.push(0);
            self.aa_nr.push(0);
            return;
        }
        let nr = len - 1;
        let off = self.aa_2mer.len();
        self.aa_2mer.reserve(nr);
        for j in 0..nr {
            let c0 = unsafe { *iseq.get_unchecked(j) } as i32;
            let c1 = unsafe { *iseq.get_unchecked(j + 1) } as i32;
            self.aa_2mer.push((c0 * naa1 + c1) as u16);
        }
        self.aa_off.push(off);
        self.aa_nr.push(nr);
    }

    /// Returns `(ra, rb_opt)` for representative table index `rep_table_idx`.
    /// When `rb_opt` is `None`, the representative contains no skipped `N` 4-mers,
    /// so `ra` is exact for ALL 256 4-mer codes including `TTTT` (`0xFF`).
    #[inline]
    pub fn get_est(&self, rep_table_idx: usize) -> Option<(&[u8], Option<&[u8]>)> {
        let a_off = *self.est_a_off.get(rep_table_idx)?;
        if a_off == usize::MAX {
            return None;
        }
        let nr = self.est_nr[rep_table_idx];
        let ra = &self.est_a[a_off..a_off + nr];
        let b_off = self.est_b_off[rep_table_idx];
        let rb = if b_off == usize::MAX {
            None
        } else {
            Some(&self.est_b[b_off..b_off + nr])
        };
        Some((ra, rb))
    }

    #[inline]
    pub fn get_est_bp(
        &self,
        rep_table_idx: usize,
    ) -> Option<crate::bitplane_diag::RepBitplane<'_>> {
        self.bp.get(rep_table_idx)
    }

    #[inline]
    pub fn get_aa(&self, rep_table_idx: usize) -> Option<&[u16]> {
        let nr = *self.aa_nr.get(rep_table_idx)?;
        let off = self.aa_off[rep_table_idx];
        Some(&self.aa_2mer[off..off + nr])
    }
}

/// Scratch buffers for the vectorised diagonal counter (one per worker thread).
#[derive(Default)]
pub struct SimdDiag {
    /// Protein query 2-mers grouped by complexity weight 1..=2.
    /// Positions are strictly ascending within each group.
    aa_grp_b: [Vec<u32>; 3],
    aa_grp_c: [Vec<u16>; 3],

    /// EST query 4-mers split into 5 groups (positions strictly ascending in each):
    /// - group 0: `TTTT` (`0xFF`, weight 1) — the only code that needs `rb` when rep has `N`.
    /// - group 1: `{AAAA, CCCC, GGGG}` (weight 1, never `0xFF`).
    /// - groups 2..=4: complexity weights 2, 3, 4 (never `0xFF`).
    grp_b: [Vec<u32>; 5],
    grp_c: [Vec<u8>; 5],

    /// Fallback buffers when called without a `RepDiagCache` (e.g. unit tests / compute_distance).
    fallback_aa: Vec<u16>,
    fallback_ra: Vec<u8>,
    fallback_rb: Vec<u8>,

    /// Small edge scratch buffers (`<= 3072` bytes/elems) for boundary query positions
    /// whose chunk window overlaps `< 0` or `>= nr`.
    edge_u8: Vec<u8>,
    edge_u16: Vec<u16>,

    /// Query bitplanes & fallback cache for AVX-512 VPOPCNTDQ bitplane diagonal counting.
    q_bp: crate::bitplane_diag::QueryBitplane,
    fallback_bp: crate::bitplane_diag::RepBitplaneCache,

    /// Per-diagonal accumulators, indexed from `band_b`.
    pub cnt: Vec<u16>,
    pub cpx: Vec<u16>,
}

impl SimdDiag {
    /// Group the query's protein 2-mer codes by complexity weight (1 or 2).
    pub fn prepare_query_aa(&mut self, seqi: &[u8], size: i32, naa1: i32) {
        for v in 1..3 {
            self.aa_grp_b[v].clear();
            self.aa_grp_c[v].clear();
        }
        let nq = size - 1;
        if nq <= 0 {
            return;
        }
        for b in 0..nq as usize {
            let c0 = unsafe { *seqi.get_unchecked(b) };
            let c1 = unsafe { *seqi.get_unchecked(b + 1) };
            let code = (c0 as i32 * naa1 + c1 as i32) as u16;
            let w = 1 + (c0 != c1) as usize;
            self.aa_grp_b[w].push(b as u32);
            self.aa_grp_c[w].push(code);
        }
    }

    /// Group the query's nucleotide 4-mer codes by complexity weight, isolating `TTTT` (`0xFF`)
    /// into group 0 so groups 1..=4 never branch on `0xFF`.
    pub fn prepare_query(&mut self, seqi: &[u8], size: i32, use_bitplane: bool) {
        if use_bitplane && crate::bitplane_diag::bitplane_diag_supported() {
            self.q_bp.prepare(seqi, size);
            return;
        }
        for v in 0..5 {
            self.grp_b[v].clear();
            self.grp_c[v].clear();
        }
        let nq = size - 3;
        if nq <= 0 {
            return;
        }
        for b in 0..nq as usize {
            let c0 = unsafe { *seqi.get_unchecked(b) };
            let c1 = unsafe { *seqi.get_unchecked(b + 1) };
            let c2 = unsafe { *seqi.get_unchecked(b + 2) };
            let c3 = unsafe { *seqi.get_unchecked(b + 3) };
            if (c0 | c1 | c2 | c3) >= 4 {
                continue;
            }
            let code = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
            let g = if code == 0xFF {
                0
            } else {
                1 + (c0 != c1) as usize + (c1 != c2) as usize + (c2 != c3) as usize
            };
            self.grp_b[g].push(b as u32);
            self.grp_c[g].push(code);
        }
    }
}

/// Outcome of `simd_diag_count_est`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EstDiagStatus {
    /// Fall back to scalar `diag_test_aapn_est`.
    Fallback,
    /// `simd.cnt` and `simd.cpx` are filled identically to scalar.
    Done,
    /// Mathematically proven `best_sum < min_required_aas`: caller can set `best_sum = 0`.
    EarlyReject,
}

/// Binary-search slice of ascending `u32` positions for first index with `pos >= target`.
#[inline(always)]
fn lower_bound_u32(slice: &[u32], target: isize) -> usize {
    if target <= 0 {
        return 0;
    }
    let t = target as u32;
    slice.partition_point(|&x| x < t)
}

// =============================================================================
// AVX-512 kernels (x86_64: 64 bytes / 32 u16 lanes per ZMM)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_est_range<const NT: usize>(
    bs: &[u32],
    cs: &[u8],
    i_start: usize,
    i_end: usize,
    rep: *const u8,
    base_off: isize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    use core::arch::x86_64::*;
    if i_start >= i_end {
        return;
    }
    let ones = std::hint::black_box(_mm512_set1_epi8(1));
    let wv = _mm512_set1_epi16(weight);
    let mut i = i_start;
    while i < i_end {
        let stop = (i + 255).min(i_end);
        let mut acc = [_mm512_setzero_si512(); NT];
        while i < stop {
            let qc = *cs.get_unchecked(i);
            let b = *bs.get_unchecked(i) as isize;
            let p = rep.offset(base_off + b);
            let qv = _mm512_set1_epi8(qc as i8);
            for (t, a) in acc.iter_mut().enumerate() {
                let rv = _mm512_loadu_si512(p.add(t * 64) as *const __m512i);
                let k = _mm512_cmpeq_epi8_mask(qv, rv);
                *a = _mm512_mask_add_epi8(*a, k, *a, ones);
            }
            i += 1;
        }
        for (t, a) in acc.iter().enumerate() {
            let lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(*a));
            let hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(*a, 1));
            let cp = cnt.add(t * 64);
            let pp = cpx.add(t * 64);
            let c0 = _mm512_loadu_si512(cp as *const __m512i);
            let c1 = _mm512_loadu_si512(cp.add(32) as *const __m512i);
            _mm512_storeu_si512(cp as *mut __m512i, _mm512_add_epi16(c0, lo));
            _mm512_storeu_si512(cp.add(32) as *mut __m512i, _mm512_add_epi16(c1, hi));
            let q0 = _mm512_loadu_si512(pp as *const __m512i);
            let q1 = _mm512_loadu_si512(pp.add(32) as *const __m512i);
            let (wlo, whi) = match weight {
                1 => (lo, hi),
                2 => (_mm512_slli_epi16(lo, 1), _mm512_slli_epi16(hi, 1)),
                4 => (_mm512_slli_epi16(lo, 2), _mm512_slli_epi16(hi, 2)),
                _ => (_mm512_mullo_epi16(lo, wv), _mm512_mullo_epi16(hi, wv)),
            };
            _mm512_storeu_si512(pp as *mut __m512i, _mm512_add_epi16(q0, wlo));
            _mm512_storeu_si512(pp.add(32) as *mut __m512i, _mm512_add_epi16(q1, whi));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_est_dispatch(
    bs: &[u32],
    cs: &[u8],
    i_start: usize,
    i_end: usize,
    rep: *const u8,
    base_off: isize,
    nt: usize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    macro_rules! call {
        ($($n:literal),*) => {
            match nt {
                $( $n => avx512_est_range::<$n>(bs, cs, i_start, i_end, rep, base_off, weight, cnt, cpx), )*
                _ => unreachable!(),
            }
        };
    }
    call!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_aa_range<const NT: usize>(
    bs: &[u32],
    cs: &[u16],
    i_start: usize,
    i_end: usize,
    rep: *const u16,
    base_off: isize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    use core::arch::x86_64::*;
    if i_start >= i_end {
        return;
    }
    let ones = std::hint::black_box(_mm512_set1_epi16(1));
    let mut acc = [_mm512_setzero_si512(); NT];
    for i in i_start..i_end {
        let qc = *cs.get_unchecked(i);
        let b = *bs.get_unchecked(i) as isize;
        let p = rep.offset(base_off + b);
        let qv = _mm512_set1_epi16(qc as i16);
        for (t, a) in acc.iter_mut().enumerate() {
            let rv = _mm512_loadu_si512(p.add(t * 32) as *const __m512i);
            let k = _mm512_cmpeq_epi16_mask(qv, rv);
            *a = _mm512_mask_add_epi16(*a, k, *a, ones);
        }
    }
    for (t, a) in acc.iter().enumerate() {
        let cp = cnt.add(t * 32);
        let pp = cpx.add(t * 32);
        let c0 = _mm512_loadu_si512(cp as *const __m512i);
        let q0 = _mm512_loadu_si512(pp as *const __m512i);
        _mm512_storeu_si512(cp as *mut __m512i, _mm512_add_epi16(c0, *a));
        let wa = if weight == 2 {
            _mm512_add_epi16(*a, *a)
        } else {
            *a
        };
        _mm512_storeu_si512(pp as *mut __m512i, _mm512_add_epi16(q0, wa));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_aa_dispatch(
    bs: &[u32],
    cs: &[u16],
    i_start: usize,
    i_end: usize,
    rep: *const u16,
    base_off: isize,
    nt: usize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    macro_rules! call {
        ($($n:literal),*) => {
            match nt {
                $( $n => avx512_aa_range::<$n>(bs, cs, i_start, i_end, rep, base_off, weight, cnt, cpx), )*
                _ => unreachable!(),
            }
        };
    }
    call!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
}

// =============================================================================
// AVX2 kernels (x86_64: 32 bytes / 16 u16 lanes per YMM)
// `_mm256_cmpeq_epi8` yields 0xFF (-1) on match, so `acc = sub(acc, cmp)` adds +1
// in a single branchless instruction across ports 0/1/5 with no AVX-512 downclock.
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_est_range<const NT: usize>(
    bs: &[u32],
    cs: &[u8],
    i_start: usize,
    i_end: usize,
    rep: *const u8,
    base_off: isize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    use core::arch::x86_64::*;
    if i_start >= i_end {
        return;
    }
    let wv = _mm256_set1_epi16(weight);
    let mut i = i_start;
    while i < i_end {
        let stop = (i + 255).min(i_end);
        let mut acc = [_mm256_setzero_si256(); NT];
        while i < stop {
            let qc = *cs.get_unchecked(i);
            let b = *bs.get_unchecked(i) as isize;
            let p = rep.offset(base_off + b);
            let qv = _mm256_set1_epi8(qc as i8);
            for (t, a) in acc.iter_mut().enumerate() {
                let rv = _mm256_loadu_si256(p.add(t * 32) as *const __m256i);
                let eq = _mm256_cmpeq_epi8(qv, rv);
                *a = _mm256_sub_epi8(*a, eq);
            }
            i += 1;
        }
        for (t, a) in acc.iter().enumerate() {
            let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(*a));
            let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(*a, 1));
            let cp = cnt.add(t * 32);
            let pp = cpx.add(t * 32);
            let c0 = _mm256_loadu_si256(cp as *const __m256i);
            let c1 = _mm256_loadu_si256(cp.add(16) as *const __m256i);
            _mm256_storeu_si256(cp as *mut __m256i, _mm256_add_epi16(c0, lo));
            _mm256_storeu_si256(cp.add(16) as *mut __m256i, _mm256_add_epi16(c1, hi));
            let q0 = _mm256_loadu_si256(pp as *const __m256i);
            let q1 = _mm256_loadu_si256(pp.add(16) as *const __m256i);
            let (wlo, whi) = match weight {
                1 => (lo, hi),
                2 => (_mm256_slli_epi16(lo, 1), _mm256_slli_epi16(hi, 1)),
                4 => (_mm256_slli_epi16(lo, 2), _mm256_slli_epi16(hi, 2)),
                _ => (_mm256_mullo_epi16(lo, wv), _mm256_mullo_epi16(hi, wv)),
            };
            _mm256_storeu_si256(pp as *mut __m256i, _mm256_add_epi16(q0, wlo));
            _mm256_storeu_si256(pp.add(16) as *mut __m256i, _mm256_add_epi16(q1, whi));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_est_dispatch(
    bs: &[u32],
    cs: &[u8],
    i_start: usize,
    i_end: usize,
    rep: *const u8,
    base_off: isize,
    nt: usize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    macro_rules! call {
        ($($n:literal),*) => {
            match nt {
                $( $n => avx2_est_range::<$n>(bs, cs, i_start, i_end, rep, base_off, weight, cnt, cpx), )*
                _ => unreachable!(),
            }
        };
    }
    call!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_aa_range<const NT: usize>(
    bs: &[u32],
    cs: &[u16],
    i_start: usize,
    i_end: usize,
    rep: *const u16,
    base_off: isize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    use core::arch::x86_64::*;
    if i_start >= i_end {
        return;
    }
    let mut acc = [_mm256_setzero_si256(); NT];
    for i in i_start..i_end {
        let qc = *cs.get_unchecked(i);
        let b = *bs.get_unchecked(i) as isize;
        let p = rep.offset(base_off + b);
        let qv = _mm256_set1_epi16(qc as i16);
        for (t, a) in acc.iter_mut().enumerate() {
            let rv = _mm256_loadu_si256(p.add(t * 16) as *const __m256i);
            let eq = _mm256_cmpeq_epi16(qv, rv);
            *a = _mm256_sub_epi16(*a, eq);
        }
    }
    for (t, a) in acc.iter().enumerate() {
        let cp = cnt.add(t * 16);
        let pp = cpx.add(t * 16);
        let c0 = _mm256_loadu_si256(cp as *const __m256i);
        let q0 = _mm256_loadu_si256(pp as *const __m256i);
        _mm256_storeu_si256(cp as *mut __m256i, _mm256_add_epi16(c0, *a));
        let wa = if weight == 2 {
            _mm256_add_epi16(*a, *a)
        } else {
            *a
        };
        _mm256_storeu_si256(pp as *mut __m256i, _mm256_add_epi16(q0, wa));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_aa_dispatch(
    bs: &[u32],
    cs: &[u16],
    i_start: usize,
    i_end: usize,
    rep: *const u16,
    base_off: isize,
    nt: usize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    macro_rules! call {
        ($($n:literal),*) => {
            match nt {
                $( $n => avx2_aa_range::<$n>(bs, cs, i_start, i_end, rep, base_off, weight, cnt, cpx), )*
                _ => unreachable!(),
            }
        };
    }
    call!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
}

// =============================================================================
// ARM NEON kernels (aarch64: 16 bytes / 8 u16 lanes per Q register)
// =============================================================================

#[cfg(target_arch = "aarch64")]
unsafe fn neon_est_range<const NT: usize>(
    bs: &[u32],
    cs: &[u8],
    i_start: usize,
    i_end: usize,
    rep: *const u8,
    base_off: isize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    use core::arch::aarch64::*;
    if i_start >= i_end {
        return;
    }
    let wv = vdupq_n_u16(weight as u16);
    let mut i = i_start;
    while i < i_end {
        let stop = (i + 255).min(i_end);
        let mut acc = [vdupq_n_u8(0); NT];
        while i < stop {
            let qc = *cs.get_unchecked(i);
            let b = *bs.get_unchecked(i) as isize;
            let p = rep.offset(base_off + b);
            let qv = vdupq_n_u8(qc);
            for (t, a) in acc.iter_mut().enumerate() {
                let rv = vld1q_u8(p.add(t * 16));
                let eq = vceqq_u8(qv, rv);
                *a = vsubq_u8(*a, eq);
            }
            i += 1;
        }
        for (t, a) in acc.iter().enumerate() {
            let lo = vmovl_u8(vget_low_u8(*a));
            let hi = vmovl_u8(vget_high_u8(*a));
            let cp = cnt.add(t * 16);
            let pp = cpx.add(t * 16);
            vst1q_u16(cp, vaddq_u16(vld1q_u16(cp), lo));
            vst1q_u16(cp.add(8), vaddq_u16(vld1q_u16(cp.add(8)), hi));
            vst1q_u16(pp, vmlaq_u16(vld1q_u16(pp), lo, wv));
            vst1q_u16(pp.add(8), vmlaq_u16(vld1q_u16(pp.add(8)), hi, wv));
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_est_dispatch(
    bs: &[u32],
    cs: &[u8],
    i_start: usize,
    i_end: usize,
    rep: *const u8,
    base_off: isize,
    nt: usize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    macro_rules! call {
        ($($n:literal),*) => {
            match nt {
                $( $n => neon_est_range::<$n>(bs, cs, i_start, i_end, rep, base_off, weight, cnt, cpx), )*
                _ => unreachable!(),
            }
        };
    }
    call!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_aa_range<const NT: usize>(
    bs: &[u32],
    cs: &[u16],
    i_start: usize,
    i_end: usize,
    rep: *const u16,
    base_off: isize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    use core::arch::aarch64::*;
    if i_start >= i_end {
        return;
    }
    let mut acc = [vdupq_n_u16(0); NT];
    for i in i_start..i_end {
        let qc = *cs.get_unchecked(i);
        let b = *bs.get_unchecked(i) as isize;
        let p = rep.offset(base_off + b);
        let qv = vdupq_n_u16(qc);
        for (t, a) in acc.iter_mut().enumerate() {
            let rv = vld1q_u16(p.add(t * 8));
            let eq = vceqq_u16(qv, rv);
            *a = vsubq_u16(*a, eq);
        }
    }
    for (t, a) in acc.iter().enumerate() {
        let cp = cnt.add(t * 8);
        let pp = cpx.add(t * 8);
        vst1q_u16(cp, vaddq_u16(vld1q_u16(cp), *a));
        let wa = if weight == 2 { vaddq_u16(*a, *a) } else { *a };
        vst1q_u16(pp, vaddq_u16(vld1q_u16(pp), wa));
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_aa_dispatch(
    bs: &[u32],
    cs: &[u16],
    i_start: usize,
    i_end: usize,
    rep: *const u16,
    base_off: isize,
    nt: usize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    macro_rules! call {
        ($($n:literal),*) => {
            match nt {
                $( $n => neon_aa_range::<$n>(bs, cs, i_start, i_end, rep, base_off, weight, cnt, cpx), )*
                _ => unreachable!(),
            }
        };
    }
    call!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
}

// =============================================================================
// Zero-copy padded chunk driver (EST) & boundary-splitting driver (AA)
// =============================================================================

/// Zero-copy EST chunk driver: requires `rep` to be flanked by at least `EST_PAD`
/// valid sentinel bytes before `rep.as_ptr()` and after `rep.as_ptr().add(rep.len())`.
#[inline]
unsafe fn run_est_chunk_padded(
    backend: SimdBackend,
    bs: &[u32],
    cs: &[u8],
    rep: &[u8],
    o0: isize,
    nt: usize,
    lanes: usize,
    weight: i16,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    if bs.is_empty() {
        return;
    }
    let nr = rep.len() as isize;
    let w = (nt * lanes) as isize;
    debug_assert!((w as usize) <= EST_PAD);
    let active_start = lower_bound_u32(bs, 1 - o0 - w);
    let active_end = lower_bound_u32(bs, nr - o0);
    if active_start >= active_end {
        return;
    }
    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => {
            avx512_est_dispatch(
                bs,
                cs,
                active_start,
                active_end,
                rep.as_ptr(),
                o0,
                nt,
                weight,
                cnt,
                cpx,
            );
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => {
            avx2_est_dispatch(
                bs,
                cs,
                active_start,
                active_end,
                rep.as_ptr(),
                o0,
                nt,
                weight,
                cnt,
                cpx,
            );
        }
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => {
            neon_est_dispatch(
                bs,
                cs,
                active_start,
                active_end,
                rep.as_ptr(),
                o0,
                nt,
                weight,
                cnt,
                cpx,
            );
        }
        SimdBackend::None => unreachable!(),
    }
}

#[inline]
unsafe fn run_aa_chunk(
    backend: SimdBackend,
    bs: &[u32],
    cs: &[u16],
    rep: &[u16],
    o0: isize,
    nt: usize,
    lanes: usize,
    weight: i16,
    edge: &mut Vec<u16>,
    cnt: *mut u16,
    cpx: *mut u16,
) {
    if bs.is_empty() {
        return;
    }
    let nr = rep.len() as isize;
    let w = (nt * lanes) as isize;
    let active_start = lower_bound_u32(bs, 1 - o0 - w);
    let active_end = lower_bound_u32(bs, nr - o0);
    if active_start >= active_end {
        return;
    }

    let dispatch = |i0: usize, i1: usize, ptr: *const u16, off: isize| match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => avx512_aa_dispatch(bs, cs, i0, i1, ptr, off, nt, weight, cnt, cpx),
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => avx2_aa_dispatch(bs, cs, i0, i1, ptr, off, nt, weight, cnt, cpx),
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => neon_aa_dispatch(bs, cs, i0, i1, ptr, off, nt, weight, cnt, cpx),
        SimdBackend::None => unreachable!(),
    };

    if nr >= w {
        let mid_start = lower_bound_u32(bs, -o0).clamp(active_start, active_end);
        let mid_end = lower_bound_u32(bs, nr - o0 - w + 1).clamp(mid_start, active_end);

        if mid_start < mid_end {
            dispatch(mid_start, mid_end, rep.as_ptr(), o0);
        }
        if active_start < mid_start {
            let wu = w as usize;
            let copy_len = wu.min(rep.len());
            let need = wu + copy_len + wu;
            edge.clear();
            edge.resize(need, u16::MAX);
            edge[wu..wu + copy_len].copy_from_slice(&rep[..copy_len]);
            dispatch(active_start, mid_start, edge.as_ptr(), wu as isize + o0);
        }
        if mid_end < active_end {
            let wu = w as usize;
            let src_start = rep.len().saturating_sub(wu);
            let copy_len = rep.len() - src_start;
            let need = copy_len + wu;
            edge.clear();
            edge.resize(need, u16::MAX);
            edge[..copy_len].copy_from_slice(&rep[src_start..]);
            dispatch(mid_end, active_end, edge.as_ptr(), o0 - src_start as isize);
        }
    } else {
        let wu = w as usize;
        let need = wu + rep.len() + wu;
        edge.clear();
        edge.resize(need, u16::MAX);
        edge[wu..wu + rep.len()].copy_from_slice(rep);
        dispatch(active_start, active_end, edge.as_ptr(), wu as isize + o0);
    }
}

/// Fill `simd.cnt/cpx` for nucleotide 4-mers using AVX-512 VPOPCNTDQ bitplanes
/// (when available) or pre-cached AVX-512/AVX2/NEON byte-compare slices.
pub fn simd_diag_count_est(
    simd: &mut SimdDiag,
    iseq2: &[u8],
    cached: Option<(&[u8], Option<&[u8]>)>,
    cached_bp: Option<crate::bitplane_diag::RepBitplane<'_>>,
    len1: i32,
    len2: i32,
    band_b: i32,
    band_e: i32,
    band_width: i32,
    min_required_aas: i32,
    use_bitplane: bool,
) -> EstDiagStatus {
    if use_bitplane && crate::bitplane_diag::bitplane_diag_supported() {
        if len1 > SIMD_DIAG_MAX_LEN1 || band_b > band_e || len2 < 4 || len1 < 4 {
            return EstDiagStatus::Fallback;
        }
        let outcome = if let Some(rep_bp) = cached_bp {
            crate::bitplane_diag::bitplane_diag_est(
                &mut simd.q_bp,
                rep_bp,
                len1,
                len2,
                band_b,
                band_e,
                band_width,
                min_required_aas,
                &mut simd.cnt,
                &mut simd.cpx,
            )
        } else {
            simd.fallback_bp.clear();
            simd.fallback_bp.push_est(&iseq2[..len2 as usize]);
            let rep_bp = simd.fallback_bp.get(0).unwrap();
            crate::bitplane_diag::bitplane_diag_est(
                &mut simd.q_bp,
                rep_bp,
                len1,
                len2,
                band_b,
                band_e,
                band_width,
                min_required_aas,
                &mut simd.cnt,
                &mut simd.cpx,
            )
        };
        return match outcome {
            crate::bitplane_diag::BitplaneOutcome::EarlyReject => EstDiagStatus::EarlyReject,
            crate::bitplane_diag::BitplaneOutcome::Full => EstDiagStatus::Done,
            crate::bitplane_diag::BitplaneOutcome::Unsupported => EstDiagStatus::Fallback,
        };
    }

    let backend = detect_backend();
    if backend == SimdBackend::None {
        return EstDiagStatus::Fallback;
    }
    if len1 > SIMD_DIAG_MAX_LEN1 || band_b > band_e || len2 < 4 || len1 < 4 {
        return EstDiagStatus::Fallback;
    }

    let (lanes, max_nt) = match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => (64usize, 16usize),
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => (32usize, 12usize),
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => (16usize, 16usize),
        SimdBackend::None => return EstDiagStatus::Fallback,
    };

    let nr = (len2 - 3) as usize;
    let span = (band_e - band_b + 1) as usize;
    let o0 = band_b as isize - len1 as isize + 1;

    let acc_len = span + lanes;
    if simd.cnt.len() < acc_len {
        simd.cnt.resize(acc_len, 0);
        simd.cpx.resize(acc_len, 0);
    }

    // Prepare padded fallback encoding only if no cached rep slice was provided.
    let mut use_fallback_rb = false;
    if cached.is_none() {
        simd.fallback_ra.clear();
        simd.fallback_ra.reserve(EST_PAD + nr + EST_PAD);
        simd.fallback_ra.resize(EST_PAD, 0xFF);
        simd.fallback_rb.clear();
        let mut has_skip = false;
        for j in 0..nr {
            let c0 = unsafe { *iseq2.get_unchecked(j) };
            let c1 = unsafe { *iseq2.get_unchecked(j + 1) };
            let c2 = unsafe { *iseq2.get_unchecked(j + 2) };
            let c3 = unsafe { *iseq2.get_unchecked(j + 3) };
            if (c0 | c1 | c2 | c3) >= 4 {
                has_skip = true;
                break;
            }
            simd.fallback_ra
                .push((c0 << 6) | (c1 << 4) | (c2 << 2) | c3);
        }
        if has_skip {
            use_fallback_rb = true;
            simd.fallback_ra.truncate(EST_PAD);
            simd.fallback_rb.reserve(EST_PAD + nr + EST_PAD);
            simd.fallback_rb.resize(EST_PAD, 0x00);
            for j in 0..nr {
                let c0 = unsafe { *iseq2.get_unchecked(j) };
                let c1 = unsafe { *iseq2.get_unchecked(j + 1) };
                let c2 = unsafe { *iseq2.get_unchecked(j + 2) };
                let c3 = unsafe { *iseq2.get_unchecked(j + 3) };
                if (c0 | c1 | c2 | c3) >= 4 {
                    simd.fallback_ra.push(0xFF);
                    simd.fallback_rb.push(0x00);
                } else {
                    let c = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                    simd.fallback_ra.push(c);
                    simd.fallback_rb.push(c);
                }
            }
            simd.fallback_rb.resize(EST_PAD + nr + EST_PAD, 0x00);
        }
        simd.fallback_ra.resize(EST_PAD + nr + EST_PAD, 0xFF);
    }

    simd.cnt[..acc_len].fill(0);
    simd.cpx[..acc_len].fill(0);

    let mut cnt = std::mem::take(&mut simd.cnt);
    let mut cpx = std::mem::take(&mut simd.cpx);

    let (ra, rb_opt): (&[u8], Option<&[u8]>) = match cached {
        Some((a, b)) => (a, b),
        None => (
            &simd.fallback_ra[EST_PAD..EST_PAD + nr],
            if use_fallback_rb {
                Some(&simd.fallback_rb[EST_PAD..EST_PAD + nr])
            } else {
                None
            },
        ),
    };

    let chunk_cap = max_nt * lanes;
    let mut done = 0usize;
    while done < span {
        let take = (span - done).min(chunk_cap);
        let nt = take.div_ceil(lanes);
        let chunk_o0 = o0 + done as isize;
        unsafe {
            let cnt_p = cnt.as_mut_ptr().add(done);
            let cpx_p = cpx.as_mut_ptr().add(done);

            // Group 0: `TTTT` (0xFF), weight 1. Uses `rb` (0x00 sentinel) when rep has N;
            // when rep has no N, `ra` is flanked by `0xFF`, so copy boundary only if needed.
            if !simd.grp_b[0].is_empty() {
                if let Some(rb) = rb_opt {
                    run_est_chunk_padded(
                        backend,
                        &simd.grp_b[0],
                        &simd.grp_c[0],
                        rb,
                        chunk_o0,
                        nt,
                        lanes,
                        1,
                        cnt_p,
                        cpx_p,
                    );
                } else {
                    // `ra` has `0xFF` padding which would match `TTTT` (0xFF) if read OOB;
                    // clamp group 0 to interior + edge only when group 0 is non-empty!
                    let bs = &simd.grp_b[0];
                    let cs = &simd.grp_c[0];
                    let nr_i = ra.len() as isize;
                    let w = (nt * lanes) as isize;
                    let active_start = lower_bound_u32(bs, 1 - chunk_o0 - w);
                    let active_end = lower_bound_u32(bs, nr_i - chunk_o0);
                    if active_start < active_end {
                        let dispatch =
                            |i0: usize, i1: usize, ptr: *const u8, off: isize| match backend {
                                #[cfg(target_arch = "x86_64")]
                                SimdBackend::Avx512 => avx512_est_dispatch(
                                    bs, cs, i0, i1, ptr, off, nt, 1, cnt_p, cpx_p,
                                ),
                                #[cfg(target_arch = "x86_64")]
                                SimdBackend::Avx2 => {
                                    avx2_est_dispatch(bs, cs, i0, i1, ptr, off, nt, 1, cnt_p, cpx_p)
                                }
                                #[cfg(target_arch = "aarch64")]
                                SimdBackend::Neon => {
                                    neon_est_dispatch(bs, cs, i0, i1, ptr, off, nt, 1, cnt_p, cpx_p)
                                }
                                SimdBackend::None => unreachable!(),
                            };
                        if nr_i >= w {
                            let mid_start =
                                lower_bound_u32(bs, -chunk_o0).clamp(active_start, active_end);
                            let mid_end = lower_bound_u32(bs, nr_i - chunk_o0 - w + 1)
                                .clamp(mid_start, active_end);
                            if mid_start < mid_end {
                                dispatch(mid_start, mid_end, ra.as_ptr(), chunk_o0);
                            }
                            if active_start < mid_start {
                                let wu = w as usize;
                                let copy_len = wu.min(ra.len());
                                simd.edge_u8.clear();
                                simd.edge_u8.resize(wu + copy_len + wu, 0x00);
                                simd.edge_u8[wu..wu + copy_len].copy_from_slice(&ra[..copy_len]);
                                dispatch(
                                    active_start,
                                    mid_start,
                                    simd.edge_u8.as_ptr(),
                                    wu as isize + chunk_o0,
                                );
                            }
                            if mid_end < active_end {
                                let wu = w as usize;
                                let src_start = ra.len().saturating_sub(wu);
                                let copy_len = ra.len() - src_start;
                                simd.edge_u8.clear();
                                simd.edge_u8.resize(copy_len + wu, 0x00);
                                simd.edge_u8[..copy_len].copy_from_slice(&ra[src_start..]);
                                dispatch(
                                    mid_end,
                                    active_end,
                                    simd.edge_u8.as_ptr(),
                                    chunk_o0 - src_start as isize,
                                );
                            }
                        } else {
                            let wu = w as usize;
                            simd.edge_u8.clear();
                            simd.edge_u8.resize(wu + ra.len() + wu, 0x00);
                            simd.edge_u8[wu..wu + ra.len()].copy_from_slice(ra);
                            dispatch(
                                active_start,
                                active_end,
                                simd.edge_u8.as_ptr(),
                                wu as isize + chunk_o0,
                            );
                        }
                    }
                }
            }
            // Groups 1..=4: weights 1..=4, never 0xFF, zero-copy direct read from padded `ra`!
            for g in 1..5usize {
                if !simd.grp_b[g].is_empty() {
                    run_est_chunk_padded(
                        backend,
                        &simd.grp_b[g],
                        &simd.grp_c[g],
                        ra,
                        chunk_o0,
                        nt,
                        lanes,
                        g as i16,
                        cnt_p,
                        cpx_p,
                    );
                }
            }
        }
        done += take;
    }

    simd.cnt = cnt;
    simd.cpx = cpx;
    EstDiagStatus::Done
}

/// Fill `simd.cnt/cpx` for protein 2-mers using pre-cached representative slices
/// (or on-the-fly fallback encoding when `cached` is `None`).
pub fn simd_diag_count_aa(
    simd: &mut SimdDiag,
    naa1: i32,
    iseq2: &[u8],
    cached: Option<&[u16]>,
    len1: i32,
    len2: i32,
    band_b: i32,
    band_e: i32,
) -> bool {
    let backend = detect_backend();
    if backend == SimdBackend::None {
        return false;
    }
    if len1 > SIMD_DIAG_MAX_LEN1 || band_b > band_e || len2 < 2 || len1 < 2 {
        return false;
    }

    let (lanes, max_nt) = match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512 => (32usize, 16usize),
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => (16usize, 12usize),
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => (8usize, 16usize),
        SimdBackend::None => return false,
    };

    let nr = (len2 - 1) as usize;
    let span = (band_e - band_b + 1) as usize;
    let o0 = band_b as isize - len1 as isize + 1;

    let acc_len = span + lanes;
    if simd.cnt.len() < acc_len {
        simd.cnt.resize(acc_len, 0);
        simd.cpx.resize(acc_len, 0);
    }
    simd.cnt[..acc_len].fill(0);
    simd.cpx[..acc_len].fill(0);

    if cached.is_none() {
        simd.fallback_aa.clear();
        simd.fallback_aa.reserve(nr);
        for j in 0..nr {
            let c0 = unsafe { *iseq2.get_unchecked(j) } as i32;
            let c1 = unsafe { *iseq2.get_unchecked(j + 1) } as i32;
            simd.fallback_aa.push((c0 * naa1 + c1) as u16);
        }
    }

    let mut cnt = std::mem::take(&mut simd.cnt);
    let mut cpx = std::mem::take(&mut simd.cpx);
    let mut edge = std::mem::take(&mut simd.edge_u16);

    let rep = cached.unwrap_or_else(|| &simd.fallback_aa[..nr]);
    let chunk_cap = max_nt * lanes;
    let mut done = 0usize;
    while done < span {
        let take = (span - done).min(chunk_cap);
        let nt = take.div_ceil(lanes);
        let chunk_o0 = o0 + done as isize;
        unsafe {
            let cnt_p = cnt.as_mut_ptr().add(done);
            let cpx_p = cpx.as_mut_ptr().add(done);
            for w in 1..3usize {
                if !simd.aa_grp_b[w].is_empty() {
                    run_aa_chunk(
                        backend,
                        &simd.aa_grp_b[w],
                        &simd.aa_grp_c[w],
                        rep,
                        chunk_o0,
                        nt,
                        lanes,
                        w as i16,
                        &mut edge,
                        cnt_p,
                        cpx_p,
                    );
                }
            }
        }
        done += take;
    }

    simd.cnt = cnt;
    simd.cpx = cpx;
    simd.edge_u16 = edge;
    true
}
