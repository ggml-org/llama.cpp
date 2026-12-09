# bench-qwen3 - Qwen3-0.6B 端侧推理基准（llama.cpp）

课程项目：题目（一）Qwen / Gemma —— 量化与推理优化，比较不同后端/配置的性能。
本目录是本项目**新增**的全部内容，应用在 llama.cpp fork 之上，不修改上游代码。

## 目录

```
bench-qwen3/
  scripts/
    build.ps1          # MSVC + CMake 构建（含本机 MSBuild tracker 修复）
    run_all.ps1        # 一键复现：环境 -> 构建 -> 模型 -> 跑分 -> 分析 -> 校验
    fetch_models.py    # 从 ModelScope 拉取各量化档 GGUF（重试 + SHA256 校验）
    run_bench.ps1      # llama-bench 跑分，输出 CSV
    mem.ps1            # --load-mode none 下的稳定内存测量
    run_ppl.ps1        # 固定语料上的 perplexity
    bandwidth.ps1      # 编译并运行 STREAM 带宽基准（stream.cpp）
    make_corpus.py     # 由仓库 docs 生成固定 ppl 语料
    d3_run.ps1         # 线程扫描与 P/E 核亲和性实验
    d4_run.ps1         # KV 类型、上下文深度、批大小实验
    d5_server.ps1      # 启动 llama-server 做并发压测（调用 server_bench.py）
    server_bench.py    # 并发请求的延迟/聚合吞吐采集
    verify_outputs.ps1 # 贪心输出一致性校验（不同 -t/-b 必须一致）
    summarize.py       # 汇总所有 CSV 为 summary.csv/md
    analyze.py         # D2 量化对比表与图
    analyze3.py        # D3 线程/亲和性表与图
    analyze4.py        # D4 KV/上下文/内存表与图
    analyze5.py        # D5 构建变体/并发表与图
    merge_raw.py       # 把每次运行的 CSV 合并为每天一个
    env.ps1            # 记录机器/工具链环境
  results/
    raw/               # 原始 CSV、ppl/mem JSON、verify.json
    d2-table.md        # 量化对比
    d3-table.md        # 线程扫描
    d3-affinity.md     # P/E 核
    d4-kv.md           # KV 类型 x 深度
    d4-batch.md        # 批大小
    d4-mem.md          # 内存曲线
    d5-builds.md       # 构建变体
    d5-server.md       # 并发压测
    fig-d2.png ... fig-d5.png
  README.md
```

## 一键复现

```powershell
# 完整流程（约 40 分钟，含全部实验）
.\scripts\run_all.ps1

# 快速自检（约 30 秒：构建跳过、只跑 3 个线程点 + 一致性校验）
.\scripts\run_all.ps1 -Quick -SkipBuild -SkipModels
```

单步使用：

```powershell
.\scripts\build.ps1
python .\scripts\fetch_models.py Qwen3-0.6B-Q4_K_M.gguf
.\scripts\run_bench.ps1 -Tag demo -Threads 8 -P 512 -N 128 -R 5
python .\scripts\analyze.py
```

## 结果摘要（同机实测，详见 results/）

- 量化：Q4_K_M 是甜点（PPL 20.23、65.1 t/s、692 MiB）；Q8_0 只降 5.5% PPL，但 decode 慢 45%、内存多 32%。
- 线程：decode 在 6 线程到顶（86% 峰值带宽），28 线程反而降 15%；prefill 到 16 线程仍在涨。
- P/E 核：P 核单核吞吐约为 E 核的 1.5 倍；显式绑核比不绑更慢，不要绑。
- KV：f16 每 token 0.109 MiB、q8_0 0.058 MiB；q8_0 省 31% 内存，但必须开 flash attention，prefill 慢 2-6 倍。
- 并发：llama-server 8 并发聚合 190 t/s（单请求 3.8 倍），延迟 1.29 s → 2.08 s。
- 构建：GGML_NATIVE 主要利好 prefill（+13%）；关 OpenMP 两者都降（-18% / -11%）。

## 本机已知问题与规避

| 问题 | 规避 |
| --- | --- |
| MSBuild 文件跟踪器在受限沙箱下失败，cl.exe 报 `Compiler terminating` / `TRK0002` | 构建传 `/p:TrackFileAccess=false`（build.ps1 已内置） |
| CMake ZERO_CHECK 重新生成失败/挂起 | configure 加 `-DCMAKE_SUPPRESS_REGENERATION=ON` |
| 并行编译偶发中止 | 固定 `/m:1`（串行，约 2 分钟） |
| PowerShell/curl/git 走 schannel 访问 https 失败 | 下载改走 Python urllib（fetch_models.py） |
| 笔记本用电池时 CPU 降频，吞吐掉 30% 以上 | 测前确认 `PowerLineStatus = Online`（D4 踩过） |
| q8_0 KV 需要 flash attention | 相关命令都带 `-fa on` |

## 测量口径

- 每个配置 `llama-bench -r N` 重复取均值，CSV 原样保存，不手工改数。
- 内存用 `llama-cli --load-mode none` + 20 ms 采样峰值；mmap 的 RSS 受页缓存影响，不用。
- 质量用 `llama-perplexity` 在固定语料（仓库 docs 拼接，SHA256 已记录）上测，只做档位间相对比较。
- 贪心输出一致性由 `verify_outputs.ps1` 保证：不同 `-t/-b` 必须逐字相同。

## 数据来源

- 上游：https://github.com/ggml-org/llama.cpp （MIT）
- 模型：https://www.modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF （Apache-2.0）
- 基座：Qwen3-0.6B（Apache-2.0）
