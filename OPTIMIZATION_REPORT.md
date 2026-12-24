# `cdhit-rs_speedup` 性能优化总结报告

## 一、 核心优化成果一览

测试环境：WSL Debian（`rustc 1.100.1`），Intel Core i7-11800H（8 核 16 线程，AVX-512F/BW/VL/VBMI2/VPOPCNTDQ + AVX2），32 GB RAM。  
正确性基准：干净原版 C++ CD-HIT 4.8.1（`cdhit/` 目录源码编译）。

### 1. 真实数据集抽样对比（与干净原版 C++ 在对应测试配置下字节级一致）

| 数据集与参数（`-M 0 -T 16`） | 原版 C++ (`cdhit/`) | 原版 `cdhit-rs` | **`cdhit-rs_speedup`** | 相比原版 C++ 加速 | 相比 `cdhit-rs` 加速 | 实测最大 RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gran-every22.fa` (`-c 0.8 -G 0 -s 0.9 -aL 0.9 -aS 0.9`) | 40.57s (155.9s CPU) | 24.27s (85.3s CPU) | **7.38s** (79.7s CPU) | **5.50x** | **3.29x** | 119.9 MiB |
| `gran-every22.fa` (`-c 0.9 -n 8`) | 46.38s (532.4s CPU) | 26.20s (268.9s CPU) | **13.87s** (197.8s CPU) | **3.34x** | **1.89x** | 104.5 MiB |
| `pep_50k.fa` (`-c 0.9 -n 5`) | 7.23s (92.4s CPU) | 1.72s (7.0s CPU) | **1.38s** (5.8s CPU) | **5.24x** | **1.25x** | 204.1 MiB |
| `pep_200k.fa` (`-c 0.9 -n 5`) | — | 10.00s (56.1s CPU) | **8.12s** (52.1s CPU) | — | **1.23x** | 609.8 MiB |
| `pep_200k.fa` (`-c 0.9 -n 5 -M 400 -T 16`) | — | — | **9.42s** (61.9s CPU) | — | — | **297.8 MiB** (< 400M) |
| `gran-every22.fa` (`-c 0.8 -G 0 -s 0.9 -aL 0.9 -aS 0.9 -M 120 -T 16`) | — | — | **8.66s** (90.5s CPU) | — | — | **117.7 MiB** (< 120M) |

### 2. 全量真实数据集运行计时（`-M 0 -T 16`，仅验证完成耗时与簇数，未与原版 C++ 做全量逐字节对比）

| 全量数据集 | 规模 | 命令与参数 | 墙钟耗时 | 总 CPU 时间 | 聚类簇数 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `pep.longest.fa` | 1,031,765 条蛋白序列（482 MB） | `cd-hit -c 0.9 -n 5 -M 0 -T 16` | **114.01s（1.90 分钟）** | 537.38s | 411,130 |
| `gran.LTRlib.redundant.fa` | 71,260 条 LTR 核酸序列（274 MB） | `cd-hit-est -c 0.8 -G 0 -s 0.9 -aL 0.9 -aS 0.9 -M 0 -T 16` | **895.24s（14.92 分钟）** | 12,585.43s（14.1 核利用率） | 9,876 |

> 说明：上表为优化版在全量数据集上的耗时与产出统计（用于评估大数据集吞吐与内存稳定性）；正确性等价证明以第 3 节与第三章的固定差分测试、随机 fuzz 差分测试及抽样真实数据对标结果为准。

### 3. 全部 6 个子程序单线程回归与对比（`-T 1`）

所有 6 个子程序共用 `cdhit_common.rs` 核心引擎，均自动获益并通过原版 C++ 字节级验证：

| 测试用例 | 子程序 | 原版 C++ (ms) | 原版 `cdhit-rs` (ms) | **`cdhit-rs_speedup` (ms)** | 相比原版 C++ | 相比 `cdhit-rs` | 输出对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `prot_90` | `cd-hit` | 69.9 | 25.9 | **21.9** | **3.19x** | 1.18x | EXACT |
| `prot_70` | `cd-hit` | 44.7 | 25.2 | **24.6** | **1.81x** | 1.02x | EXACT |
| `prot_50` | `cd-hit` | 33.3 | 18.2 | **18.6** | **1.79x** | 0.97x | EXACT |
| `prot_90_g1` | `cd-hit` | 69.6 | 27.2 | **24.9** | **2.80x** | 1.10x | EXACT |
| `est_95` | `cd-hit-est` | 80.5 | 51.4 | **27.5** | **2.93x** | 1.87x | EXACT |
| `est_85` | `cd-hit-est` | 169.3 | 100.7 | **110.5** | **1.53x** | 0.91x | EXACT |
| `est_80` | `cd-hit-est` | 122.2 | 56.0 | **36.9** | **3.31x** | 1.52x | EXACT |
| `est_gz` | `cd-hit-est` | 45.9 | 26.1 | **19.5** | **2.36x** | 1.34x | EXACT |
| `2d_70` | `cd-hit-2d` | 30.5 | 15.0 | **12.0** | **2.54x** | 1.25x | EXACT |
| `est2d_90` | `cd-hit-est-2d` | 52.8 | 28.6 | **27.4** | **1.92x** | 1.04x | EXACT |
| `454_95` | `cd-hit-454` | 20.8 | 9.6 | **9.0** | **2.31x** | 1.06x | EXACT |
| `div_4` | `cd-hit-div` | 6.2 | 12.2 | **3.2** | **1.92x** | 3.81x | EXACT |

---

## 二、 实施的核心优化项与设计取舍

### 新增与修改模块
- **`src/band_align.rs`**：2-row DP 替代巨型二维 `i64` `score_mat`，回溯期精确即时重构分数；数学严格等价的 `i32` 缩放快速路径覆盖 100% 长序列；整趟循环提升至 **AVX-512 (`i32x16`, `vpermd`/`vpermi2d`/`vpmovdb`)** 与 **AVX2 (`i32x8`)**，引入 **4 步 Kogge-Stone 无循环前缀最大水平空位传播**（带精确 `jump == 0` 守卫以 100% 匹配单矩阵 DP 语义），比对阶段 CPU 提速约 **2.5x**。
- **`src/simd_diag.rs`**：补齐 **AVX-512 / AVX2 / ARM NEON** 三平台向量化对角线计数；在 `WordTable` 上预缓存带前后 1024B 哨兵填充的代表序列 4-mer 数组（零拷贝零清零），拆分 `TTTT (0xFF)` 至独立组消除内循环分支；跳过无用的蛋白标量倒排索引构造。
- **`src/bitplane_diag.rs`**：面向高阈值核酸（`-c >= 0.85`）的 **AVX-512 VPOPCNTDQ 496-bit 位平面两阶段对角线核**（4 倍更小内存占用 + 4-cycle 无跨道移位 `eq4_ub` 上界剪枝 + stride-8 四对角线寄存器复用），零漏报剔除 95%+ 不合格候选，在 `gran-every22 -c 0.9` 上再提速 **1.36x**。
- **`src/word_cache.rs` & 统一 `-M` 缓存预算**：多块聚类时并行一次性预编码全库去重 `(word, count)` 至分片紧凑 `u32` 数组；在指定 `-M` 时先从总预算中扣除基础 `mem_need`、`WordTable` 预估空间与额外 worker 缓冲，再在剩余额度内为 `SmallWordTable`、`SeqWordCache` 与 `RepDiagCache`/`RepBitplaneCache` 分配独立子预算。三类新增缓存均按真实 `Vec` 容量（含 `SeqWordCache` 构建期每线程 `raw` 缓冲与 `SmallWordTable` rehash 瞬态峰值）在分配前后均执行 **release 模式生效**的上限检查，并在超限时立即释放/降级回退（同时保持原版 C++ 块切分边界不变；说明：`Vec::reserve_exact` 语义允许自定义分配器返回大于请求值的容量，因此在非标准分配器下超额会在扩容后被立即检出并释放，且进程总 RSS 仍包含原版 `MinimalMemory` 估算框架与分配器自身开销，所测 `-M` 样本峰值 RSS 均低于设定值）。`-M 0` 路径同样在序列判定冗余后立即释放其序列缓冲；乱序 `.gz` 输出按预算上限（4–64 MiB）自动溢出到临时文件单趟流式回写。
- **`src/thread_pool.rs` & `src/delta_table.rs`**：轻量级常驻自旋+条件变量线程池（内置 `WaveGuard` 与 `catch_unwind` + `DoneGuard`，无论主线程或后台 worker panic 均先安全汇合并传播 panic，避免死锁与栈上裸指针悬垂）；`do_clustering` 块内采用确定性投机微批次并行建表 + L2 驻留开放寻址 `SmallWordTable` 增量对账，并在 `-aL` 长度断崖触发 `len < min_red` 提前返回时严格复现原版 C++ 的残留 k-mer 缓冲前缀语义。
- **`src/cdhit_common.rs` & `src/cdhit_est*.rs`**：
  - `WordTable` 单元素桶高位内联标签（`INLINE_TAG`）消除长尾 k-mer 二次跳转、稀疏清空、紧凑 SoA `rep_len`/`rep_cid`、`[lo_rep, hi_rep)` 长度二分前置裁剪与 `u16` 窄计数数组；
  - 4 指令位运算 `revcomp_kmer` 替代最高 64 MB `comp_aan_idx` 查表；EST 反向链按正向命中 `cluster_id` 提前截断并延迟反向互补；
  - `LineReader::fgets` 零每行堆分配、1 MB 缓冲读写、Unix `pread`（`FileExt::read_exact_at`）消除随机回写缓冲抖动、`.gz` 乱序单趟流式解压、`flate2` 切换 `zlib-rs`、`write_extra_*` 扁平 CSR 写出、`Cargo.toml` 启用 `lto = "fat"`。

### 刻意忽略的路线图条目（防破坏一致性）
- **未启用 `-g 1` `update_aax_cutoff` 写回 `param`**：`NAA_STAT` 是经验统计表而非严格鸽巢下界，动态收紧 `param.aa1_cutoff/aas_cutoff/aan_cutoff` 会误剪枝高相似度匹配，破坏与原版 C++ 的字节级一致。

---

## 三、 正确性验证范围、已知限制与使用方式

- `cargo test --release --locked`：**36/36** 全部通过（24 项原集成单测 + 12 项库内单测，涵盖：
  - `band_align` 专项单测：对标 2D `i64` 参考实现，逐单元交叉验证 `scalar` / `AVX2` / `AVX-512` 与 `i64` 回退路径，覆盖多带宽、超长水平空位及 200 组随机蛋白/核酸/454 用例；
  - `thread_pool` 异常路径单测：后台 worker panic 传播与恢复、主线程 panic 时等待后台完成防悬垂指针、主/后台同时 panic；
  - 内存预算与 `.gz` 溢出单测：`SeqWordCache`（含 300bp/`budget=1216` 最小复现、多线程与 escape 压测）、`RepDiagCache`/`RepBitplaneCache` 及 `SmallWordTable`（含 rehash）的真实 `Vec` 容量上限验证，以及乱序 `.gz` 临时文件单趟溢出回写验证；
  - `bitplane_matches_scalar_exact` 与 `simd_diag` 标量一致性单测）。
- `tests/difftest.sh` 对标干净原版 C++ 4.8.1（`cdhit/`）：
  - **AVX-512 后端：270/270 通过**；
  - **AVX2 后端（`CDHIT_SIMD=avx2 CDHIT_ALIGN_SIMD=avx2`）：270/270 通过**；
  - **纯标量后端（`CDHIT_SIMD=none CDHIT_ALIGN_SIMD=none`）：270/270 通过**；
  - 已纳入 `-aL 0.7 -aS 0.7 -b 10 -mask N` 长度断崖回归用例（`tests/data/dna_length_cliff.fna`，覆盖 `-T 1`、多线程及 `-M 15`）。
- 随机差分 Fuzz（对标干净原版 C++）：
  - 120 组专门构造陡峭长度断崖的 EST + 蛋白种子 ×（默认 `-M` / 紧凑 `-M`）×（`-T 1` / `-T 16`）共 **480/480 字节级一致**；
  - 核酸对角线随机 fuzzer（80 组随机参数与掩码/均聚物用例）**80/80 零分歧**。
- **平台验证边界说明**：本机为 x86-64 环境，已实测验证 AVX-512、AVX2 与标量路径；**ARM NEON 后端（`src/simd_diag.rs`）已完成代码实现，但尚未在 ARM64 实机或交叉仿真环境中运行验证**。
- 最终产物位置：`cdhit-rs_speedup/target/release/cdhit` 及 6 个子程序软链（`cd-hit`、`cd-hit-est`、`cd-hit-2d`、`cd-hit-est-2d`、`cd-hit-454`、`cd-hit-div`）。
- 常用运行示例（WSL / Linux）：
  ```bash
  ./cdhit-rs_speedup/target/release/cd-hit-est -i gran.LTRlib.redundant.fa -o gran.nr.fa -c 0.8 -G 0 -s 0.9 -aL 0.9 -aS 0.9 -M 0 -T 16
  ./cdhit-rs_speedup/target/release/cd-hit     -i pep.longest.fa -o pep.nr.fa -c 0.9 -n 5 -M 0 -T 16
  ```
