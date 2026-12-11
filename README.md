# ETCRC · 论文实验 v0.2

在新的 Linux GPU 主机上，用 `paper.py` 运行 **When to Let a Reasoning Model Reconsider** 的实验。主方法用同一基础模型采集反事实树，从完整叶路径的效用训练一个全维 Hidden 线性控制器，冻结后在五个数据集上评测。每种在线配置独立运行四轮。

## 在新主机上开始

需要可读取仓库的账号、Git、Linux x86_64、Python 3.11（含 venv）、支持锁定 CUDA 构建的 NVIDIA 驱动，以及有权访问的数据和模型。以下命令以单张卡运行 Qwen3-8B。每个实例在单卡上放下 BF16 权重和 32,768 上下文的 KV；32B 需要相应容量。部署在多机时，先约定相同的 Git 提交和 campaign 名称。

```bash
git clone --branch main https://github.com/Ourovainth/ETCRC.git
cd ETCRC
export ETCRC_CAMPAIGN=acl_v02_01
bash setup_paper.sh --model qwen3-8b
python3.11 paper.py doctor --model qwen3-8b --gpu 0
python3.11 paper.py tree --model qwen3-8b --gpu 0 --background
```

`setup_paper.sh` 安装带哈希的依赖、构建冻结题单、下载指定 revision 并核对文件内容。可用 `PYTHON=/path/to/python3.11` 指定解释器，已有完整权重时传 `--snapshot qwen3-8b=/path/to/snapshot`。`bash setup_paper.sh --help` 列出离线安装、数据准备和多模型选项。模型实际路径保存在 `configs/runtime.paper.<model>.local.json`。普通启动命令会自动使用安装好的环境。不要将环境、私有题面或大模型权重提交到代码库。

`tree` 依次完成采集、CPU 训练、在线选轮、冻结和五集测试。主方法默认 K3；Qwen3-8B 从该模型同一套 K4 物理归档取 K3 视图，同时支持深度消融。训练使用 500 道固定 MATH train 题；无触发题保留采集记录，只有有根的题进入目标。100 道验证题上，三个候选各做四轮。按 `20480 × 总答对数 − 总生成 Token` 选择最高者，平局优先较早轮次。部署每遇到合法事件都可决策，`p_S > 0.5` 执行 Suppress。模型输入不含剩余控制次数 h。

常用的独立命令如下。任选一行启动一个方法；并行运行时为各进程显式分配有余量的 GPU。

```bash
python3.11 paper.py vanilla    --model qwen3-8b --gpu 0
python3.11 paper.py nothinking --model qwen3-8b --gpu 0
python3.11 paper.py tale       --model qwen3-8b --gpu 0
python3.11 paper.py deer       --model qwen3-8b --gpu 0
python3.11 paper.py cgrs       --model qwen3-8b --gpu 0
python3.11 paper.py as         --model qwen3-8b --gpu 0
python3.11 paper.py random     --model qwen3-8b --gpu 0
```

加 `--background` 可断开终端，命令会打印 PID 和日志位置。机器重启后用同一提交、campaign 和参数再执行。每题作答与判分单独落盘；每 25 题核验后封片。判分失败会保留作答及错误记录，重试只补缺失步骤。E6 被中断时重新计时整个 50 题区块。模型不会在所有命令结束后继续占卡。首次实际运行之前可用下列命令核对任务和目录。

```bash
python3.11 paper.py plan --model qwen3-8b --method tree
python3.11 paper.py status
python3.11 paper.py fidelity --model qwen3-8b --method deer --gpu 0
```

## 实验与公共配置

每个模型均使用自己的固定权重、原生模板、Tokenizer、EOS 和 Trigger ID 映射，见[九个模型配置](configs/paper/models.json)和[逐词形审计](configs/paper/references/sr18_trigger_map_2026-12-11.csv)。支持的参数如下。

| 系列 | `--model` |
|---|---|
| Qwen3 | `qwen3-4b`、`qwen3-8b`、`qwen3-14b`、`qwen3-32b` |
| DeepSeek-R1-Distill-Qwen | `deepseek-r1-distill-qwen-7b`、`deepseek-r1-distill-qwen-14b`、`deepseek-r1-distill-qwen-32b` |
| DeepSeek-R1-Distill-Llama、QwQ | `deepseek-r1-distill-llama-8b`、`qwq-32b` |

所有主序列使用 vLLM、BF16、贪心、B16384。**训练采树与 E5 无思考上限**，已有前缀计入 B16384。**在线验证、五集评测和 E6 使用 think_ratio=0.6**。ETCRC、AS 和 Random 在思考段内按各模型映射得到的 SR18 判定；Suppress 在提交前屏蔽完整集合再取剩余最高 logit。Random 在每个合法事件独立抛公平硬币。DEER、CGRS 保留各自的触发、门控、试答、转段和提前结束机制。TALE-EP 的 `[[0]]` 与解析失败得到的 `-1` 均继续进入解答。NoThinking 使用 Ma 的预填充前缀，一次解答。主表计费包括主回答、全部试答和预算估算。[基线适配说明](configs/paper/BASELINE_FIDELITY.md)列出每项保留机制和覆盖参数。45 份随包的[参考验收记录](release/fidelity)可用于检查。每个模型与基线的现场 CPU 样例记录保存到 campaign 的 `release/fidelity/`。

| 实验 | 范围和启动方式 | 主要产物（相对 campaign 根） |
|---|---|---|
| E1 主实验 | 9 模型；`tree`、`vanilla`、`nothinking`、`tale`、`deer`、`cgrs` | `E1_main/` |
| E2 动作消融 | 9 模型；`as`、`random`。Vanilla 与主方法引用 E1 | `E2_actions/` |
| E3 输入消融 | Qwen3-8B、Distill-Qwen-7B、Distill-Llama-8B。分别运行 `tree --feature cheap`、`pca32_hidden`、`pca32_hidden_plus_cheap`；全维 Hidden 引用 E1 | `E3_features/` |
| E4 训练深度 | Qwen3-8B；`tree --depth 1`、`2`、`4`，K3 引用 E1。均无 h 且在线决策次数不限 | `E4_depth/` |
| E5 抑制分数 | Qwen3-8B、Distill-Llama-8B 的主控制器冻结后运行 `e5`；按冻结合格顺序最多取 100 个同前缀检查点/模型，双臂各一次干预后恢复 Vanilla，重复四轮 | `E5_score/` |
| E6 时延 | Qwen3-8B、Qwen3-32B，主控制器就绪后运行 `e6`；六种方法按轮次轮换顺序，每次 50 题，负载 1 和 8，四轮 | `E6_runtime/` |

```bash
python3.11 paper.py tree --model qwen3-8b --feature pca32_hidden --gpu 1
python3.11 paper.py tree --model qwen3-8b --depth 2 --gpu 1
python3.11 paper.py e5 --model qwen3-8b --gpu 1
python3.11 paper.py e6 --model qwen3-8b --gpu 1
```

采集和事件策略默认最多在途 8 题，DEER/CGRS 默认 4 题，`--batch-size` 可按显存调整；E6 固定按协议计时。模型驻留在当前运行阶段，使用前缀缓存，完整路径共享后缀计算结果时保留逻辑路径与实算成本。阶段结束释放临时 KV。不同批次的浮点差异允许存在。公开协议及全部任务组合见[科学配置](configs/paper/protocol.json)、[主矩阵](configs/paper/RUN_MATRIX.csv)、[辅助矩阵](configs/paper/AUXILIARY_MATRIX.csv)。

## 分片、回传与汇总

输出默认写入 `results/paper-v0.2/$ETCRC_CAMPAIGN/`。可用 `--workspace /path/to/work` 或 `ETCRC_WORKSPACE` 更换根目录。`--memory 0.7` 表示单个进程可使用的整卡显存比例。下面展示拆开一个任务的方式。分片编号从 0 开始；多机分配**不重叠**的模型、方法、数据集、轮次或分片，同一科学任务使用相同的 campaign 和提交。

```bash
python3.11 paper.py collect --model qwen3-8b --gpu 0 --shard 0
# 汇齐同一模型全部 20 个采集分片后
python3.11 paper.py fit --model qwen3-8b
python3.11 paper.py validate --model qwen3-8b --gpu 0 --epoch 40 --repeat 1 --shard 0
# 所有候选、四轮、每轮四个验证分片归集后
python3.11 paper.py select --model qwen3-8b
python3.11 paper.py tree --test-only --model qwen3-8b --gpu 0 --dataset MATH500 --repeat 1 --shard 0
```

多站点静态分工也可以一条命令生成。清单列出可执行命令、分片、租约与尝试编号，生成清单不会提交任务。

```bash
python3.11 scripts/paper_assign.py --campaign "$ETCRC_CAMPAIGN" --sites site_a,site_b --stage test --output /tmp/etcrc-assign
```

五集规模依次为 MATH500 500、AMC23 40、AIME24 30、AIME25 30、GPQA_D 198。验收目标是 84 个唯一配置，正式五集共 268,128 个作答，另有 25,200 个验证作答。E2–E4 的引用不增加作答数。

外机将已封存分片导出成目录，保留原样传到获授权的存储。下面的例子使用 Vanilla 的 MATH500 第一片。多片可重复传入 `--include`。涉及树或控制器时一同交付清单引用的 Hidden、视图、权重、预处理与验证证据。不要用 `git add -f results` 公开上传题面、参考答案或模型轨迹。

```bash
python3.11 paper.py export --bundle /tmp/etcrc-part-001 \
  --include E1_main/qwen3-8b/Qwen3-8B__Vanilla/test/MATH500/r01/shards/s0000
# 协调主机，使用相同提交和 ETCRC_CAMPAIGN
python3.11 paper.py import --bundle /path/to/etcrc-part-001
python3.11 paper.py report
```

`reports/E1/` 至 `reports/E6/` 保存结果与来源。E1–E4 的 `rounds.jsonl`、`datasets.jsonl`、`macro.jsonl` 分别记录逐轮、四轮均值和五集等权均值；`missing.jsonl` 指明未齐的配置，`refs.jsonl` 指回实际产物。调用账本中的重复输入以前缀长度及后缀无损存储，`runner.paper_cells.restore_calls` 可逐调用恢复完整输入、输出 ID 并核对摘要。[E5、E6 与外机交接细则](docs/paper-audits-and-delivery.md)说明断线恢复和冲突处理。

## 检验安装

```bash
PYTHONPATH=src:vendor .venv-eval/bin/python -m unittest discover -s tests -v
python3.11 paper.py plan --model qwen3-8b
```

硬件冒烟命令见 `scripts/check_paper_gpu.py --help`。使用合成题验证实际 vLLM 调用及判分，输出放在正式 campaign 以外。[工程验证记录](docs/PAPER_V02_VERIFICATION.md)区分单元测试、实际权重推理和仍待在目标硬件上运行的实验。旧的实验包保留在[历史入口说明](docs/legacy-executors.md)。
