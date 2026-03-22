# TaylorSeer-FLUX 远端实机教训

日期：2026-03-21

## 结论

这次没有卡在“代码不会跑”，而是卡在“大模型远端冷启动”。

`TaylorSeer-FLUX` 虽然是 test-only / inference-only，但它一点也不轻。首次真实运行依赖一整套 Hugging Face 模型和权重，不是只下载一个 FLUX 文件就结束。

真正的阻塞顺序是：

1. `mygov5` 自动绑定错了 repo，选成了 `TaylorSeer-HunyuanVideo`，不是 `TaylorSeer-FLUX`
2. 自动生成的远端脚本把 Windows 路径硬编码进了 bash，Linux 远端不能直接执行
3. 远端原有的 `TaylorSeer-FLUX` 目录是不完整残件，不能直接复用
4. 远端 Python 包不全，缺 `transformers`、`huggingface_hub`、`safetensors`、`einops` 等
5. baseline 真正启动后，远端无法直连 `huggingface.co`
6. 切到 `hf-mirror.com` 后，小文件可达，但大模型下载卡在磁盘空间和超时

## 这次证明了什么

### 1. 问题不在 GPU 显存

本次远端是 `RTX 4090 48GB`。

这次没跑起来，不是因为显存先爆，而是因为模型根本没有完整落地到远端磁盘和缓存。

换句话说：

- 显存决定“模型到了以后能不能推理”
- 网络和磁盘决定“模型能不能先到机器上”

本次主要死在第二层。

### 2. FLUX 不是真的“小”

`TaylorSeer-FLUX` 的真实冷启动依赖至少包括：

- `black-forest-labs/FLUX.1-schnell`
- `ae.safetensors`
- `openai/clip-vit-large-patch14`
- `google/t5-v1_1-xxl`

实际最重的往往不是 FLUX 主权重，而是 `T5-XXL`。

经验上，这类链路首次冷启动很容易进入 `70GB+` 的缓存和下载量级。

### 3. “自动化”不等于“无前提”

`TaylorSeer` 的自动化依赖一个隐含前提：

- 网络通
- HF 可达
- 磁盘够
- 权重能下
- 缓存不会丢

只要这些前提没被满足，所谓一键运行就会变成“把隐藏问题集中爆出来”。

### 4. `mygov5` 不会自动让基础设施问题消失

`mygov5` 适合做实验编排，不适合替代模型基础设施准备。

正确顺序应该是：

1. 先把远端变成 `FLUX-ready machine`
2. 再让 `mygov5` 去复用这台已经准备好的机器

如果反过来做，`mygov5` 只会把失败过程自动化。

## 这次已经解决了什么

### 已解决

- 改回正确目标 repo：`TaylorSeer-FLUX`
- 在隔离 worktree 中重建了最小 smoke 包
- 给 `fresh_ratio_scheduler.py` 加了环境变量门控，支持 baseline / modified 单变量切换
- 写好了最小远端脚本：`prepare_env.sh`、`run_baseline.sh`、`run_modified.sh`
- 把 smoke 包上传到远端
- 补齐了远端 Python 依赖
- 修掉了 `/usr/bin/time` 缺失问题
- 修掉了 `calflops` 顶层 import 阻塞 baseline 的问题
- 证明了 `hf-mirror.com` 小文件可通

### 未解决

- 远端无法直连 `huggingface.co`
- 默认缓存空间不足以舒服地承载 `T5-XXL`
- 大文件镜像下载存在 timeout
- baseline 尚未完整生成出第一张图
- 因 baseline 未过，modified / eval 暂不应继续推进

## 这次最重要的工程教训

### 教训 1

研究代码首次上远端时，先做 import smoke，再做下载 smoke，再做单 prompt baseline。

不要一上来就跑完整 baseline / modified / eval。

### 教训 2

远端机器必须先确认四件事：

1. HF 主站或镜像是否可达
2. 是否有持久缓存盘
3. 是否已有现成模型目录
4. Python 环境是否满足最小依赖

这四项里任何一项没过，都不应该进入正式实验。

### 教训 3

不要把缓存放在默认 `/root/.cache` 就指望一切顺利。

应该显式固定：

```bash
export HF_HOME=/path/to/big_disk/hf
export HUGGINGFACE_HUB_CACHE=/path/to/big_disk/hf/hub
export TRANSFORMERS_CACHE=/path/to/big_disk/hf/transformers
export FLUX_SCHNELL=/path/to/models/flux1-schnell.safetensors
export AE=/path/to/models/ae.safetensors
```

### 教训 4

“只测试推理”不等于“环境轻量”。

不训练只意味着不需要反向传播和优化器状态，不意味着模型会变小。

### 教训 5

一台真正能跑生成式大模型的研究机，应该被当成资产维护，而不是临时容器。

应该长期保留：

- 模型目录
- HF 缓存
- 环境变量脚本
- smoke 脚本
- baseline / modified 运行脚本

## 下次正确做法

### 最优路线

1. 固定一台长期使用的远端机器
2. 先准备大盘路径作为模型和缓存目录
3. 一次性把 `FLUX / T5 / CLIP / AE` 拉齐
4. 固定 `HF_HOME` 和模型路径
5. 跑单 prompt baseline smoke
6. baseline 通过后再跑 modified
7. 最后再把这套能力挂回 `mygov5`

### 不该再犯的错误

- 不先查远端网络和磁盘就直接运行
- 不区分 `HunyuanVideo` 和 `FLUX`
- 不修正自动生成的 Windows 路径脚本就直接传到 Linux
- baseline 没过就着急跑 modified / eval

## 一句话总结

这次最大的教训不是“TaylorSeer 很难”，而是：

> 生成式大模型远端实验的第一关不是算法，而是模型基础设施。

如果基础设施没有固定下来，所谓自动化只会把失败重复得更快。

## 相关文件

- 远端实机报告：[remote_smoke_report.json](D:\python\gpugpugpu\mygov5\lab\reports\taylorseer-flux-smoke-20260321-174600\remote_smoke_report.json)
- 本地 smoke worktree：[TaylorSeer-FLUX](D:\python\gpugpugpu\mygov5\lab\worktrees\taylorseer-flux-smoke-20260321-174600\TaylorSeer-FLUX)
