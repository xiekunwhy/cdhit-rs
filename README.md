# cdhit-rs Accelerated Edition

[中文文档](README_CN.md)

This repository is an optimized derivative of [henriksson-lab/cdhit-rs](https://github.com/henriksson-lab/cdhit-rs), building on its Rust translation of CD-HIT 4.8.1 with changes to clustering, alignment, caching, parallelism, and I/O. The original CD-HIT project is [weizhongli/cdhit](https://github.com/weizhongli/cdhit).

The GPL-2.0-only license is preserved. See [OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md) for implementation notes and performance measurements.

## Programs

A single `cdhit` binary provides six subcommands. The same binary can also be invoked through a program name or a symbolic link:

| Subcommand | Alias | Purpose |
| --- | --- | --- |
| `cd-hit` | `prot` | Protein clustering |
| `cd-hit-est` | `est` | Nucleotide clustering with forward and reverse-complement screening |
| `cd-hit-2d` | `2d` | Compare a second protein database against a first database |
| `cd-hit-est-2d` | `est-2d` | Compare a second nucleotide database against a first database |
| `cd-hit-454` | `454` | Deduplicate 454 reads with indel support |
| `cd-hit-div` | `div` | Split a database into multiple parts |

Examples:

```bash
./cdhit est -i input.fa -o output.fa -c 0.8 -T 16
./cdhit prot -i proteins.fa -o output.fa -c 0.9 -n 5 -T 16

ln -s cdhit cd-hit-est
./cd-hit-est -i input.fa -o output.fa -c 0.8 -T 16
```

## Main Changes

### 1. Banded alignment engine

- Replaced the full two-dimensional `i64` score matrix with two DP score rows.
- Reconstructs scores during traceback, reducing memory traffic and cache pressure.
- Added a bounds-checked `i32` scaling fast path, with an `i64` fallback for extreme matrices and long alignments.
- Added AVX-512 `i32x16` and AVX2 `i32x8` kernels, including exact horizontal gap propagation and scalar fallbacks.
- Added direct comparisons against a two-dimensional reference DP implementation covering multiple band widths, long gaps, protein, nucleotide, and 454 cases.

### 2. Diagonal counting and SIMD

- Added AVX-512, AVX2, and ARM NEON diagonal-counting backends.
- Caches representative 2-mer/4-mer encodings to avoid repeated encoding and clearing for each candidate.
- Uses an AVX-512 VPOPCNTDQ bit-parallel two-stage kernel for high-identity nucleotide workloads: a safe upper-bound rejection pass followed by exact counting.
- Keeps scalar fallbacks, so AVX-512 is not required.
- NEON is implemented but has not yet been validated on ARM64 hardware or emulation.

### 3. Word tables and k-mer caches

- Uses inline single-entry tags in `WordTable`, reducing dependent random accesses for long-tail k-mers.
- Adds compact representative length/cluster-ID arrays and length-range pruning before word counting.
- Computes reverse-complement k-mers with register bit operations, eliminating a lookup table of up to approximately 64 MB.
- Stores deduplicated `(word, count)` entries compactly, with escape encoding for EST counts above 255 and protein counts above 1023.
- `SeqWordCache` accounts for metadata, shard capacities, and per-thread scratch buffers during construction, and disables itself when the budget is insufficient.
- `RepDiagCache` and `RepBitplaneCache` enforce budgets using actual `Vec::capacity()` values, release memory on failure, and fall back to on-demand encoding.
- `SmallWordTable` bounds normal growth and transient rehash peaks, and shrinks excess capacity detected after allocation.

### 4. Parallel clustering

- Uses a persistent worker pool instead of recreating operating-system threads for every block.
- Parallelizes table construction through deterministic speculative mini-batches and a bounded incremental word table, then commits results in the original order.
- Stops a speculative batch on length cliffs or insufficient cache budget and falls back to serial or main-table processing.
- Preserves the upstream stale k-mer buffer prefix behavior on early returns to avoid changing cluster assignments.
- Uses `WaveGuard`, `DoneGuard`, and `catch_unwind` to handle caller and worker panics without deadlocks or dangling task-context pointers.

### 5. I/O and memory control

- Reuses `LineReader` buffers instead of allocating a temporary `Vec` for every line.
- Uses `pread` for representative records in plain files on Unix, avoiding buffered random-write/seek jitter.
- Uses bounded memory, a temporary file, or chunks for out-of-order gzip output instead of buffering the entire output in one allocation.
- Uses the `zlib-rs` backend through `flate2`.
- Writes `.clstr` files through flat CSR structures rather than many small vectors.
- `-M` is specified in bytes and controls cache/table budgets; `0` disables that budget. With `-M 0`, the word cache also has a default 4 GiB safety ceiling. A larger explicit `-M` permits larger caches.
- Cache limits apply to actual capacities, but process RSS also includes input sequences, base tables, allocator metadata, and runtime overhead. `-M` is not an operating-system RSS hard limit.

## Building

### Standard release build

Rust 1.89 or newer is required:

```bash
cargo build --release
cargo test --release
```

### Fully static Linux x86-64 MUSL build

```bash
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
```

The resulting executable is:

```text
target/x86_64-unknown-linux-musl/release/cdhit
```

A prebuilt static binary and all six command symlinks are also committed in `release/linux-x86_64-static/`. The SHA-256 checksum is provided in `release/SHA256SUMS`.

Create the six compatibility links:

```bash
mkdir -p release/linux-x86_64-static
cp target/x86_64-unknown-linux-musl/release/cdhit release/linux-x86_64-static/cdhit
cd release/linux-x86_64-static
for p in cd-hit cd-hit-est cd-hit-2d cd-hit-est-2d cd-hit-454 cd-hit-div; do
  ln -s cdhit "$p"
done
```

The static executable can be copied to Linux x86-64 cluster nodes without requiring a matching glibc installation. AVX-512, AVX2, and scalar paths are selected at runtime.

## Correctness Verification

The current verification suite includes:

- `cargo test --release`: 36 unit and integration tests.
- `tests/difftest.sh` against clean C++ CD-HIT 4.8.1: 270 cases for each of the AVX-512, AVX2, and scalar backends.
- Length-cliff regressions covering the upstream early-return buffer behavior.
- Random differential tests for length cliffs and general nucleotide cases.
- Dedicated tests for DP, bitplanes, cache capacities, rehashing, thread-pool panics, and gzip spilling.

Set `CPP_DIR` to the directory containing the six clean C++ binaries and `RS_DIR` to the directory containing this project's six command entry points:

```bash
CPP_DIR=/path/to/cdhit-bin RS_DIR=/path/to/rust-bin bash tests/difftest.sh
CDHIT_SIMD=avx2 CDHIT_ALIGN_SIMD=avx2 \
  CPP_DIR=/path/to/cdhit-bin RS_DIR=/path/to/rust-bin bash tests/difftest.sh
CDHIT_SIMD=none CDHIT_ALIGN_SIMD=none \
  CPP_DIR=/path/to/cdhit-bin RS_DIR=/path/to/rust-bin bash tests/difftest.sh
```

## Performance Reference

These measurements come from the accompanying optimization report, using an Intel i7-11800H with `-M 0 -T 16`. Performance depends on sequence lengths, redundancy, options, CPU, and memory bandwidth.

| Dataset and options | C++ CD-HIT | Original cdhit-rs | This edition | Speedup vs C++ |
| --- | ---: | ---: | ---: | ---: |
| `gran-every22`, `-c 0.8 -G 0 -s 0.9 -aL 0.9 -aS 0.9` | 40.57s | 24.27s | 7.28s | 5.57x |
| `gran-every22`, `-c 0.9 -n 8` | 46.38s | 26.20s | 12.27s | 3.78x |
| `pep_50k`, `-c 0.9 -n 5` | 7.23s | 1.72s | 1.36s | 5.32x |

The report also records runtime and cluster counts for full protein and LTR datasets. Those full-dataset figures are execution statistics, not full byte-for-byte comparisons against the original implementation.

## Notes

- Thread count and first-hit ordering can affect clustering, particularly with the default `-g 0`. Use identical options and thread configurations when comparing results.
- `-G 0` and `-G 1` change both identity semantics and computational cost. Their outputs and runtimes should not be compared directly.
- Peak memory depends on input size, representative count, `-n`, `-M`, and thread count. Use `/usr/bin/time -v` to measure actual RSS on the target system.
- ARM NEON remains to be independently validated; current testing has been performed on x86-64.

## Upstream

- Rust translation upstream: [henriksson-lab/cdhit-rs](https://github.com/henriksson-lab/cdhit-rs)
- Original CD-HIT: [weizhongli/cdhit](https://github.com/weizhongli/cdhit)
