# ETCRC · Qwen3-4B / Qwen3-8B / Qwen3-14B

本地已有该候选分支时，可直接从 `bash setup.sh` 开始。下方克隆命令适用于远端已提供该分支的情况。

在能够读取本仓库的 Linux NVIDIA GPU 服务器上，先下载项目和依赖，然后用一条命令运行一种方法。默认使用 GPU 0，每个方法在同一组 798 道题上评测。

## 1. 拉取代码，准备环境

需要 Python 3.11（含 venv）、Git 和支持所选 PyTorch/vLLM CUDA 构建的 NVIDIA 驱动。每个实例在单张卡上加载完整 BF16 模型。确保服务器可以访问 PyPI、Hugging Face 和 GitHub。

```bash
git clone --branch feature/unified-executors https://github.com/Ourovainth/ETCRC.git
cd ETCRC
bash setup.sh --model qwen3-14b
```

示例使用 14B。选用原版 Qwen3-4B 或 Qwen3-8B 时，将安装和运行命令中的 `qwen3-14b` 换成 `qwen3-4b` 或 `qwen3-8b`。三个模型共享依赖环境和冻结题集。环境已装好后，添加另一模型只需执行：

```bash
PYTHONPATH=src:vendor .venv-collect/bin/python scripts/prepare_downloads.py --model qwen3-4b
```

[模型配置](../configs/models.json) 指定仓库、固定权重提交、原生模板摘要、特殊 Token 配置和 Hidden 维度。安装时按提交下载快照，生成 `configs/runtime.<model>.local.json`。已有快照时可参照 [runtime 示例](../configs/runtime.example.json) 填写该文件，指定相同提交的本地路径。三个模型的 SR18、EOS 和思考标记共用 Qwen3 口径，分别校验其原生模板。运行结果、进程锁、训练权重和评测都按 `<output_dir>/<model>/` 分开。历史 8B 项目可以继续用原无模型参数的命令和 `runtime.local.json` 续跑旧目录。

## 2. 一条命令运行一种方法

| 方法 | 在项目目录执行 |
|---|---|
| **ETCRC：全维 Hidden 线性树策略** | `python3 run.py tree --model qwen3-14b --gpu 0 --background` |
| Vanilla | `python3 run.py vanilla --model qwen3-14b --gpu 1 --background` |
| CGRS | `python3 run.py cgrs --model qwen3-14b --gpu 3 --background` |
| DEER | `python3 run.py deer --model qwen3-14b --gpu 0 --background` |
| NoThinking（Ma） | `python3 run.py nothinking --model qwen3-14b --gpu 0 --background` |
| TALE（TALE-EP） | `python3 run.py tale --model qwen3-14b --gpu 1 --background` |

卡号为示例。用 `--background` 启动后即可在同一终端输入下一条命令，或退出 SSH。各方法使用独立日志和进程锁。省略该参数会在当前终端前台运行。

两种提示基线共用五集题面、vLLM、主解题 B16384 和 DEER 判分。[方法配置](../configs/prompt_baselines.json) 保存原始提示与估计上限。

- [NoThinking（Ma 等）](https://arxiv.org/abs/2504.09858) 采用论文正文的完成思考声明，在 assistant 前缀预填思考区并闭合，接一次贪心回答。预填计入输入。
- [TALE-EP](https://github.com/Heart-Meng/TALE/tree/2ffdf22531a292f75a653ecc4c381ef97c56df99) 先由同一模型估计预算，再将软预算指令追加在原题后。适配设置为估算阶段使用 Qwen3 非思考模板、贪心、最多 256 个生成 Token；在估算回复中匹配第一个 `[[数字]]`，未匹配时用 -1，匹配到 `[[0]]` 时用 0；两者均将原值填入提示继续正式解题，并按生成答案判分。旧版 TALE 结果已存在时，须为新版运行选用新的输出目录（runtime 配置的 `output_dir`），防止混合两版结果。正式解题保持 think_ratio=0.6。汇总的总生成量包括估算和解题，另外输出平均估算 Token、未匹配数、零预算数和主解题强制闭合数。各阶段实际输入输出 Token 保存在逐题 requests.json。

### 执行配置

新建的 Qwen3 模型运行采用以下默认设置，六个方法的命令保持一致。GPU 号由 `--gpu` 指定。显存比例使用对应 runtime 的 `gpu_memory_utilization`。模型宽度、根选择、SR18 和效用参数由科学配置决定。[执行设置](../configs/execution.json) · [模型设置](../configs/models.json)

| 阶段 | 默认执行方式 |
|---|---|
| K3 采集 | vLLM 连续推进最多 8 道题，各题复用 Vanilla 主干和完成的分支。Suppress 在父检查点保存的原始 logits 上执行，续写复用显存中的前缀缓存。树的判分仍在采集环境中执行。 |
| DEER、CGRS | 每个进程运行一个方法，最多 4 道题共享一个 vLLM 实例。普通续写合批，门控与试答逐请求执行，保留题目自己的随机流和 Token 账本。 |
| 树策略验证选轮与冻结后五集评测 | 一个 vLLM 实例同时推进最多 8 题，完成一题即补位。每题独立跟踪已提交 Token、SR18 动作及思考闭合状态。三个候选轮次仍分别在相同的 100 道验证题上判分，选定控制器后再跑五集 798 题。 |
| Vanilla（含验证参考）、NoThinking、TALE | 沿用各自的单请求 vLLM 执行流程。 |

如需在小显存卡上减少并发，可在对应模型的 runtime 里设置 `collect_batch_size` 或 `tree_batch_size`（各 1–8）、`deer_batch_size` 或 `cgrs_batch_size`（1–4）。设置 `"execution_mode": "reference"` 可在新结果目录中复跑原 Transformers 采集和单请求基线。已有运行默认沿用其清单记录的执行器和并发数。切换执行器或并发数请使用新的 `output_dir`。每次运行保存模型版本、协议、执行器和软件环境；不同批形状允许出现浮点及贪心轨迹差异。

### 论文实验口径

| 协议 | 训练树思考闭合 | 五集评测思考闭合与提示 |
|---|---|---|
| 历史 DeepSeek-R1-Distill-Qwen-7B | Transformers，思考自然闭合，主生成预算 16384 | 比例 0.6，双 BOS |
| 历史 Qwen3-8B | Transformers，比例 0.6，主生成预算 16384 | 比例 0.6，Qwen3 原生模板 |
| 当前 Qwen3 模型配置 | 比例 0.6，主生成预算 16384，采集执行器记录进清单 | 比例 0.6，各模型原生模板。DEER、CGRS、NoThinking、TALE 采用各自的转段或提示机制 |

主方法以目标模型自身的 K3 树和全维 Hidden 训练线性控制器，默认报告相对同模型 Vanilla 的配对结果。7B 的 PCA、模仿目标和 Cheap 等消融保留在历史实验中，后续以独立入口维护。当前启动入口支持 Qwen3-4B、8B 和 14B。

可在 CPU 上只读复核已有结果。第一条命令从已封存树的完整路径重新计算各状态的 Q/V，第二条按冻结题序重建该方法的五集汇总。

```bash
python3 scripts/verify_archive.py --trees runs/qwen3-14b/collect/0000/result.json
python3 scripts/verify_archive.py --grades runs/qwen3-14b/VanillaRatio06 --data-dir data
```

### 查看进度与故障恢复

以 tree 为例，默认输出目录下执行：

```bash
cat runs/qwen3-14b/.jobs/tree/status.json
tail -f runs/qwen3-14b/.jobs/tree/run.log
```

状态记录当前阶段、尝试次数及异常退出。生成阶段发生可识别的 CUDA OOM 或阶段子进程被 SIGKILL 时，调度器分两次退避重试（60、120 秒）；持续显存不足需释放资源或换卡。科学数据校验失败会停止并保留错误。主机重启或调度器被终止后，重新执行同一条启动命令，已写入结果的题目会跳过，未完成题目会建立新尝试。重启后的旧状态文件可能仍显示 running，以实际进程和日志为准。轻量训练如在保存完整模型清单前中断，将从训练阶段重新开始。

安装阶段也可重复执行 `bash setup.sh`。先确认可用磁盘能容纳两套 GPU 软件、权重、树数据（包括逐事件全词表 Logits）和结果。可先用底层采集脚本的 `--limit 1` 在选定卡上估测实际磁盘与显存。服务器若按管理员策略在退出登录时清理用户全部进程，应通过该服务器的作业系统提交前台命令。

每条命令自动完成五集生成、判分和分数据集汇总。结果在 `runs/<model>/<方法名>/summary.json`，包括答题数、待复核数、正确率、平均主生成 Token、含试答的平均总 Token。中断后重新执行原命令，复用已完成的题目。快速检查面板可运行 `python3 run.py tree --model qwen3-14b --check`。

### tree 命令额外完成的工作

1. **采集**。用所选模型在原 500 道 MATH 训练题上生成 Vanilla 主干和 K3 反事实树，记录决策前 Hidden、Cheap 特征及完整路径效用。KV 保留在内存中。
2. **训练**。在训练物理状态上逐维估计均值和标准差。用完整的 2560 维（4B）、4096 维（8B）或 5120 维（14B）决策前 Hidden 训练一个带偏置的线性层，以 K3 树上完整路径的期望效用为目标。固定种子 2026110401，保存第 40、160、600 轮候选。
3. **选轮**。在独立 100 题上运行 Vanilla 和三个候选，按验证正确率损失与 Token 节省门槛选轮，冻结权重和标准化参数。若均未通过经验门槛，记录回退建议并标记诊断性评测。推理时 Sigmoid 输出严格大于 0.5 执行 Suppress。
4. **测试**。用冻结策略从新提示开始，在线决策次数不限。按题保存轨迹和评分。Vanilla、DEER、CGRS、NoThinking 和 TALE 直接进入测试。

## 实验配置

[科学配置](../configs/protocol.json) 固定 B16384、think_ratio=0.6 和 Qwen3 原生 thinking 模板。采集、验证和测试均使用该思考比例。Vanilla 和学习策略在已生成 9830 个主 Token 后按同一规则闭合思考。DEER、CGRS 保留各自的试答及转段。评测使用 DEER 对应数据集的判分逻辑，试答成本单列。

| MATH-500 | AIME24 | AIME25 | AMC23 | GPQA-D |
|---:|---:|---:|---:|---:|
| 500 | 30 | 30 | 40 | 198 |

逐题索引和固定来源见 [数据来源](../configs/data_sources.json)。模型配置中的提交号固定了新实验使用的权重版本。现有目录若含其他模型或协议的结果，程序会在续跑前检查。需要分卡或限制题数时，各阶段的底层脚本保留在 scripts/。

从早期 Hidden + Cheap 协议切换时，请给新运行指定独立的 `output_dir`。当前协议会核验运行清单，旧版控制器权重与新版线性层的格式不同。
