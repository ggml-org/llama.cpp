# bench-qwen3 - Qwen3-0.6B 端侧推理基准（llama.cpp）

课程项目：题目（一）Qwen / Gemma —— 量化与推理优化，比较不同后端/配置的性能。
本目录是本项目**新增**的全部内容，应用在 llama.cpp fork 之上，不修改上游代码。

## 目录

```
bench-qwen3/
  scripts/
    build.ps1        # MSVC + CMake 构建（含本机 MSBuild tracker 修复）
    fetch_models.py  # 从 ModelScope 拉取各量化档 GGUF（断点重试 + SHA256 校验）
    run_bench.ps1    # llama-bench 跑分 + 峰值 RSS 采样，输出 CSV
    mem.ps1          # --load-mode none 下的稳定内存测量
    run_ppl.ps1      # 固定语料上的 perplexity 测量
    bandwidth.ps1    # 编译并运行 STREAM 带宽基准（stream.cpp）
    make_corpus.py   # 由仓库 docs 生成固定 ppl 语料
    analyze.py       # 汇总为 d2-table.md/csv 与 fig-d2.png
    env.ps1          # 记录机器/工具链环境
  results/
    raw/             # 每次运行的原始 CSV、RSS JSON、命令行
  README.md
```

## 快速开始

```powershell
# 1) 构建（首次约 3 分钟）
.\scripts\build.ps1

# 2) 下载模型（Q4_K_M 约 378 MB）
python .\scripts\fetch_models.py Qwen3-0.6B-Q4_K_M.gguf

# 3) 基线：默认 28 线程
.\scripts\run_bench.ps1 -Tag d1-baseline -Threads 28 -P 512 -N 128 -R 5

# 4) 线程扫描
.\scripts\run_bench.ps1 -Tag d1-thread-scan -Threads 1,4,8,14,20,28 -P 512 -N 64 -R 3
```

## 本机已知问题与规避

| 问题 | 规避 |
| --- | --- |
| MSBuild 文件跟踪器（CL tracker）在受限沙箱下失败，cl.exe 报 `Compiler terminating` / `TRK0002` | 构建时传 `/p:TrackFileAccess=false`（build.ps1 已内置） |
| CMake ZERO_CHECK 重新生成失败/挂起 | configure 时加 `-DCMAKE_SUPPRESS_REGENERATION=ON` |
| 并行编译偶发中止 | 构建固定 `/m:1`（串行，约 2 分钟） |
| PowerShell/curl/git 走 schannel 访问 https 失败 | 模型下载改走 Python urllib（fetch_models.py） |

## 测量口径

- 每个配置用 `llama-bench -r N` 重复取均值，CSV 原样保存，不手工改数。
- 峰值内存为该次运行进程 WorkingSet64 的采样最大值（100 ms 间隔）。
- 所有结果文件带时间戳与完整命令行，见 `results/raw/*.cmd.txt`。

## 数据来源

- 上游：https://github.com/ggml-org/llama.cpp （MIT）
- 模型：https://www.modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF （Apache-2.0）
- 基座：Qwen3-0.6B（Apache-2.0）
