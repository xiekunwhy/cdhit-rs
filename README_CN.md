# cdhit-rs 加速版

[English documentation](README.md)

本仓库基于 [henriksson-lab/cdhit-rs](https://github.com/henriksson-lab/cdhit-rs) 进行二次开发，在其 CD-HIT 4.8.1 Rust 移植基础上加入了聚类、比对、缓存、并行和 I/O 优化。原始 CD-HIT 项目为 [weizhongli/cdhit](https://github.com/weizhongli/cdhit)。

本仓库保留原项目的 GPL-2.0-only 许可证。更详细的优化记录和性能数据见 [OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md)。

## 功能入口

一个 `cdhit` 二进制提供六个子命令，也支持通过命令名或软链直接调用：

| 子命令 | 简写 | 用途 |
| --- | --- | --- |
| `cd-hit` | `prot` | 蛋白序列聚类 |
| `cd-hit-est` | `est` | 核酸序列聚类，支持正反向互补链 |
| `cd-hit-2d` | `2d` | 将第二个蛋白数据库与第一个数据库比较 |
| `cd-hit-est-2d` | `est-2d` | 将第二个核酸数据库与第一个数据库比较 |
| `cd-hit-454` | `454` | 454 数据去重，允许插入缺失 |
| `cd-hit-div` | `div` | 将数据库拆分为多个部分 |

示例：

```bash
./cdhit est -i input.fa -o output.fa -c 0.8 -T 16
./cdhit prot -i proteins.fa -o output.fa -c 0.9 -n 5 -T 16

ln -s cdhit cd-hit-est
./cd-hit-est -i input.fa -o output.fa -c 0.8 -T 16
```

## 主要修改内容

### 1. 带状比对引擎

- 用两行 DP 分数缓冲替代完整二维 `i64` 分数矩阵。
- 回溯时即时重建分数，减少内存写入和缓存占用。
- 增加经过边界检查的 `i32` 缩放快速路径，极端矩阵或长序列自动回退到 `i64`。
- 提供 AVX-512 `i32x16` 和 AVX2 `i32x8` 实现，包括水平空位传播与精确的标量回退。
- 新增直接对照原版二维 DP 的单元测试，覆盖不同带宽、长空位、蛋白、核酸和 454 路径。

### 2. 对角线计数和 SIMD

- 增加 AVX-512、AVX2 和 ARM NEON 对角线计数后端。
- 缓存代表序列的 2-mer/4-mer 编码，避免每个候选重复编码和清零。
- 高阈值核酸使用 AVX-512 VPOPCNTDQ 位平面两阶段核：先用上界安全剪枝，再计算精确计数。
- 保留标量回退，不依赖 AVX-512 才能运行。
- NEON 已实现，但尚未在 ARM64 实机或仿真环境验证。

### 3. 词表与 k-mer 缓存

- `WordTable` 使用单元素内联标签，减少长尾 k-mer 的二次随机访存。
- 使用紧凑的代表序列长度和簇编号数组，以及长度区间前置过滤。
- 反向互补 k-mer 改为寄存器位运算，省去最高约 64 MB 的查找表。
- 紧凑存储去重后的 `(word, count)`，支持 EST 词频超过 255、蛋白词频超过 1023 的 escape 表示。
- `SeqWordCache` 在分配过程中限制元数据、分片容量及每线程临时缓冲；预算不足时自动禁用缓存。
- `RepDiagCache` 和 `RepBitplaneCache` 按实际 `Vec::capacity()` 限额，超额时释放缓存并回退到实时编码。
- `SmallWordTable` 对正常扩容和 rehash 瞬态峰值均设置上限，扩容后的异常容量也会收缩释放。

### 4. 并行聚类

- 使用常驻线程池，减少每个分块反复创建和销毁线程的成本。
- 通过确定性投机微批次和增量词表并行建表，随后按原顺序提交结果。
- 长度断崖或缓存预算不足时，会停止当前投机批次并回退到串行或主词表路径。
- 保留上游提前返回时的残留 k-mer 缓冲区前缀语义，避免优化导致聚类结果变化。
- 线程池通过 `WaveGuard`、`DoneGuard` 和 `catch_unwind` 处理主线程及后台线程 panic，避免死锁和失效上下文指针。

### 5. 输入输出与内存控制

- `LineReader` 复用行缓冲，避免逐行创建临时 `Vec`。
- Unix 普通文件使用 `pread` 读取代表记录，减少随机回写时的缓冲抖动。
- `.gz` 乱序输出使用有界内存、临时文件或分块处理，避免将整个输出放入单个内存数组。
- `flate2` 使用 `zlib-rs` 后端。
- `.clstr` 写出改为扁平 CSR 结构，减少大量小 `Vec`。
- `-M` 使用字节单位，控制缓存及表空间预算；`0` 表示不设置该预算。`-M 0` 下词缓存另有默认 4 GiB 安全上限，较大的显式 `-M` 可以允许更大的缓存。
- 缓存按真实容量限额，但整个进程的 RSS 还包含原始序列、基础词表、分配器及运行时开销，因此 `-M` 不是操作系统级 RSS 硬上限。

## 构建

### 常规 Release

需要 Rust 1.89 或更新版本：

```bash
cargo build --release
cargo test --release
```

### Linux x86-64 全静态 MUSL 版本

```bash
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
```

生成文件位于：

```text
target/x86_64-unknown-linux-musl/release/cdhit
```

仓库的 `release/linux-x86_64-static/` 中也已提交预编译静态二进制和全部六个命令软链，校验值见 `release/SHA256SUMS`。

可创建六个兼容命令软链：

```bash
mkdir -p release/linux-x86_64-static
cp target/x86_64-unknown-linux-musl/release/cdhit release/linux-x86_64-static/cdhit
cd release/linux-x86_64-static
for p in cd-hit cd-hit-est cd-hit-2d cd-hit-est-2d cd-hit-454 cd-hit-div; do
  ln -s cdhit "$p"
done
```

静态二进制适合拷贝到没有相同 glibc 环境的 Linux x86-64 集群。程序会在运行时选择 AVX-512、AVX2 或标量路径。

## 正确性验证

当前验证体系包括：

- `cargo test --release`：36 项单元和集成测试。
- 对干净原版 C++ CD-HIT 4.8.1 的 `tests/difftest.sh`：270 项，分别覆盖 AVX-512、AVX2 和纯标量路径。
- 长度断崖专项测试：复现上游提前返回时的残留缓冲区行为。
- 随机差分测试：长度断崖及常规核酸随机用例。
- DP、位平面、缓存容量、rehash、线程池 panic 和 `.gz` 溢出的专项测试。

运行差分测试时，`CPP_DIR` 指向干净 C++ 的六个二进制所在目录，`RS_DIR` 指向本项目的六个命令入口所在目录：

```bash
CPP_DIR=/path/to/cdhit-bin RS_DIR=/path/to/rust-bin bash tests/difftest.sh
CDHIT_SIMD=avx2 CDHIT_ALIGN_SIMD=avx2 \
  CPP_DIR=/path/to/cdhit-bin RS_DIR=/path/to/rust-bin bash tests/difftest.sh
CDHIT_SIMD=none CDHIT_ALIGN_SIMD=none \
  CPP_DIR=/path/to/cdhit-bin RS_DIR=/path/to/rust-bin bash tests/difftest.sh
```

## 性能参考

以下数据来自随附优化报告，测试环境为 Intel i7-11800H、`-M 0 -T 16`。实际速度取决于输入长度、冗余度、参数、CPU 和内存带宽。

| 数据集与参数 | 原版 C++ | 原始 cdhit-rs | 本加速版 | 相对 C++ |
| --- | ---: | ---: | ---: | ---: |
| `gran-every22`，`-c 0.8 -G 0 -s 0.9 -aL 0.9 -aS 0.9` | 40.57s | 24.27s | 7.28s | 5.57x |
| `gran-every22`，`-c 0.9 -n 8` | 46.38s | 26.20s | 12.27s | 3.78x |
| `pep_50k`，`-c 0.9 -n 5` | 7.23s | 1.72s | 1.36s | 5.32x |

报告还记录了全量蛋白和 LTR 数据的完成时间与簇数；这些全量结果属于运行统计，不等同于与原版进行全量逐字节比较。

## 使用注意事项

- 多线程 CD-HIT 的输出可能受块边界和首个命中顺序影响，尤其是默认 `-g 0`。比较结果时应使用相同参数和线程配置。
- `-G 0` 与 `-G 1` 会改变一致性判定及计算量，不能直接比较两种参数下的结果或耗时。
- 大数据集的峰值内存取决于输入规模、代表序列数量、`-n`、`-M` 和线程数，建议使用 `/usr/bin/time -v` 检查实际 RSS。
- ARM NEON 尚需独立验证；目前实际验证平台为 x86-64。

## 上游来源

- Rust 移植上游：[henriksson-lab/cdhit-rs](https://github.com/henriksson-lab/cdhit-rs)
- 原始 CD-HIT：[weizhongli/cdhit](https://github.com/weizhongli/cdhit)
