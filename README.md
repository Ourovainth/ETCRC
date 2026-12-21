# ETCRC · 论文实验 v0.2

在新的 Linux GPU 主机上，用 `paper.py` 运行 **When to Let a Reasoning Model Reconsider** 的实验。主方法用同一基础模型采集反事实树，从完整叶路径的效用训练一个全维 Hidden 线性控制器，冻结后在五个数据集上评测。每种在线配置运行三轮。

**三轮平均**　验证选轮、五集测试、E5 配对和 E6 计时共用第 1、2、3 轮，引擎种子依次为 `2026103005`、`2026103006`、`2026103007`。默认命令自动跑齐三轮，单独指定 `--repeat` 时只可选 1、2、3（E5 自动执行全部三轮）。逐集平均要求三轮齐全，五集平均给每个数据集相同权重。采树和拟合次数不变。

**[直接查看全部正式实验的 88 条启动命令](#paper-commands)**

**论文题单修订。** 本版保留旧的 `data/evaluation.jsonl`，论文入口使用 `data/evaluation.gpqa-options-v2.jsonl`。安装命令自动重建两版。GPQA-D 的 198 个正确选项已逐题核对官方文本，重新排列后 A/B/C/D 分别是 50/50/49/49。其余 600 道测试题逐字节保持不变。升级已有主机请拉取本版，重新执行下方 setup（已有权重可复用）并使用新的 campaign 名称；不要向旧 campaign 续写。[修订依据、验证办法和复用范围](docs/PAPER_V02_AUDIT_FIXES.md)

## 在新主机上开始

需要可读取仓库的账号、Git、Linux x86_64、Python 3.11（含 venv）、支持锁定 CUDA 构建的 NVIDIA 驱动，以及有权访问的数据和模型。以下命令以单张卡运行 Qwen3-8B。每个实例在单卡上放下 BF16 权重和 32,768 上下文的 KV；32B 需要相应容量。部署在多机时，先约定相同的 Git 提交和 campaign 名称。

```bash
git clone --branch main https://github.com/Ourovainth/ETCRC.git
cd ETCRC
export ETCRC_CAMPAIGN=acl_v02_r3_01
bash setup_paper.sh --model qwen3-8b --gpu 0
python3.11 paper.py doctor --model qwen3-8b --gpu 0
```

`setup_paper.sh` 安装带哈希的依赖、构建冻结题单、下载指定 revision 并核对文件内容。可用 `PYTHON=/path/to/python3.11` 指定解释器，已有完整权重时传 `--snapshot qwen3-8b=/path/to/snapshot`。`bash setup_paper.sh --help` 列出离线安装、数据准备和多模型选项。模型实际路径保存在 `configs/runtime.paper.<model>.local.json`。普通启动命令会自动使用安装好的环境。不要将环境、私有题面或大模型权重提交到代码库。

安装时用 `--gpu` 指定物理卡号或 UUID。安装检查及 `doctor --gpu` 会核对该卡的原生 BF16 能力，要求 SM80 或更新架构。若将题单放在独立磁盘，安装时传一次 `--data-dir /path/to/panels` 即可；同一检出的采树、拟合、选轮和汇总都会读取该位置。纯 CPU 协调机可执行 `bash setup_paper.sh --data-only --data-dir /path/to/panels` 记录本机路径，汇总控制器还需要已安装的评测依赖。单次覆盖依次优先采用命令行 `--data-dir`、环境变量 `ETCRC_DATA_DIR`、指定模型的本机配置和安装时登记的目录。

<details>
<summary>其他骨干如何安装？展开查看九个模型的完整准备命令</summary>

每台实验机只执行分配到的模型行。已在上一步安装 Qwen3-8B 的主机可跳过对应行。

```bash
bash setup_paper.sh --model qwen3-4b
bash setup_paper.sh --model qwen3-8b
bash setup_paper.sh --model qwen3-14b
bash setup_paper.sh --model qwen3-32b
bash setup_paper.sh --model deepseek-r1-distill-qwen-7b
bash setup_paper.sh --model deepseek-r1-distill-qwen-14b
bash setup_paper.sh --model deepseek-r1-distill-qwen-32b
bash setup_paper.sh --model deepseek-r1-distill-llama-8b
bash setup_paper.sh --model qwq-32b
```

</details>

`tree` 依次完成采集、CPU 训练、在线选轮、冻结和五集测试。主方法默认 K3；Qwen3-8B 从该模型同一套 K4 物理归档取 K3 视图，同时支持深度消融。训练使用 500 道固定 MATH train 题；无触发题保留采集记录，只有有根的题进入目标。100 道验证题上，三个候选各做三轮。按 `20480 × 总答对数 − 总生成 Token` 选择最高者，平局优先较早轮次。部署每遇到合法事件都可决策，`p_S > 0.5` 执行 Suppress。模型输入不含剩余控制次数 h。

在下方任一正式实验命令末尾加 `--background` 可断开终端，命令会打印 PID 和日志位置。机器重启后用同一提交、campaign 和参数再执行。普通评测按题保存作答和评分，每 25 题核验后封片。续跑只生成缺失的作答。判分失败或缓存评分与作答、参考或判分版本不符时，只重判对应题。E6 需要连续计时，生成中断时须重测整个 50 题区块。若 50 题已连续完成，仅显存监控失败，则保留原始测量、标记不可比，重新启动会跳过该区块。采树归档绑定原始 campaign、代码版本及每条物理轨迹的引擎凭据；从其他 campaign 复制的归档不能作为本次训练输入。此前未记录这些凭据的正式产物应留在原目录。模型不会在所有命令结束后继续占卡。首次实际运行之前可用下列命令核对任务和目录。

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
| E5 抑制分数 | Qwen3-8B、Distill-Llama-8B 的主控制器冻结后运行 `e5`；按冻结合格顺序最多取 100 个同前缀检查点/模型，双臂各一次干预后恢复 Vanilla，重复三轮 | `E5_score/` |
| E6 时延 | Qwen3-8B、Qwen3-32B，主控制器就绪后运行 `e6`；六种方法按轮次轮换顺序，每次 50 题，负载 1 和 8，三轮 | `E6_runtime/` |

采集和事件策略默认最多在途 8 题，DEER/CGRS 默认 4 题，`--batch-size` 可按显存调整；E6 固定按协议计时。模型驻留在当前运行阶段，使用前缀缓存，完整路径共享后缀计算结果时保留逻辑路径与实算成本。阶段结束释放临时 KV。不同批次的浮点差异允许存在。公开协议及全部任务组合见[科学配置](configs/paper/protocol.json)、[主矩阵](configs/paper/RUN_MATRIX.csv)、[辅助矩阵](configs/paper/AUXILIARY_MATRIX.csv)。

<a name="paper-commands"></a>

## 全部正式实验命令

下列 **88 条**为完整 campaign 的启动清单。E1–E4 有 84 个唯一五集配置，每行覆盖 MATH500、AMC23、AIME24、AIME25、GPQA_D 以及各集三轮。E5 和 E6 各用两条命令完成各自的面板。各站点先设置相同的 `ETCRC_CAMPAIGN`，准备分配到的模型，再复制对应行。示例中的 `--gpu 0` 可换成实际卡号。默认前台运行，同一块卡上逐条执行。

[E1 主实验（54）](#paper-e1) · [E2 动作消融（18）](#paper-e2) · [E3 决策前输入消融（9）](#paper-e3) · [E4 训练树深度消融（3）](#paper-e4) · [E5 抑制分数与单步反事实（2）](#paper-e5) · [E6 运行成本与时延（2）](#paper-e6)

<a name="paper-e1"></a>

### E1　主实验（54 条）

每个模型有六条独立命令。
`tree` 负责该模型的全维 Hidden K3 主策略，包含采集、训练、候选验证、冻结和五集评测。其余五种方法直接评测，可与同骨干的训练任务分卡并行。

```bash
# Qwen3-4B
python3.11 paper.py vanilla --model qwen3-4b --gpu 0
python3.11 paper.py nothinking --model qwen3-4b --gpu 0
python3.11 paper.py tale --model qwen3-4b --gpu 0
python3.11 paper.py deer --model qwen3-4b --gpu 0
python3.11 paper.py cgrs --model qwen3-4b --gpu 0
python3.11 paper.py tree --model qwen3-4b --gpu 0

# Qwen3-8B
python3.11 paper.py vanilla --model qwen3-8b --gpu 0
python3.11 paper.py nothinking --model qwen3-8b --gpu 0
python3.11 paper.py tale --model qwen3-8b --gpu 0
python3.11 paper.py deer --model qwen3-8b --gpu 0
python3.11 paper.py cgrs --model qwen3-8b --gpu 0
python3.11 paper.py tree --model qwen3-8b --gpu 0

# Qwen3-14B
python3.11 paper.py vanilla --model qwen3-14b --gpu 0
python3.11 paper.py nothinking --model qwen3-14b --gpu 0
python3.11 paper.py tale --model qwen3-14b --gpu 0
python3.11 paper.py deer --model qwen3-14b --gpu 0
python3.11 paper.py cgrs --model qwen3-14b --gpu 0
python3.11 paper.py tree --model qwen3-14b --gpu 0

# Qwen3-32B
python3.11 paper.py vanilla --model qwen3-32b --gpu 0
python3.11 paper.py nothinking --model qwen3-32b --gpu 0
python3.11 paper.py tale --model qwen3-32b --gpu 0
python3.11 paper.py deer --model qwen3-32b --gpu 0
python3.11 paper.py cgrs --model qwen3-32b --gpu 0
python3.11 paper.py tree --model qwen3-32b --gpu 0

# DeepSeek-R1-Distill-Qwen-7B
python3.11 paper.py vanilla --model deepseek-r1-distill-qwen-7b --gpu 0
python3.11 paper.py nothinking --model deepseek-r1-distill-qwen-7b --gpu 0
python3.11 paper.py tale --model deepseek-r1-distill-qwen-7b --gpu 0
python3.11 paper.py deer --model deepseek-r1-distill-qwen-7b --gpu 0
python3.11 paper.py cgrs --model deepseek-r1-distill-qwen-7b --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --gpu 0

# DeepSeek-R1-Distill-Qwen-14B
python3.11 paper.py vanilla --model deepseek-r1-distill-qwen-14b --gpu 0
python3.11 paper.py nothinking --model deepseek-r1-distill-qwen-14b --gpu 0
python3.11 paper.py tale --model deepseek-r1-distill-qwen-14b --gpu 0
python3.11 paper.py deer --model deepseek-r1-distill-qwen-14b --gpu 0
python3.11 paper.py cgrs --model deepseek-r1-distill-qwen-14b --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-14b --gpu 0

# DeepSeek-R1-Distill-Qwen-32B
python3.11 paper.py vanilla --model deepseek-r1-distill-qwen-32b --gpu 0
python3.11 paper.py nothinking --model deepseek-r1-distill-qwen-32b --gpu 0
python3.11 paper.py tale --model deepseek-r1-distill-qwen-32b --gpu 0
python3.11 paper.py deer --model deepseek-r1-distill-qwen-32b --gpu 0
python3.11 paper.py cgrs --model deepseek-r1-distill-qwen-32b --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-32b --gpu 0

# DeepSeek-R1-Distill-Llama-8B
python3.11 paper.py vanilla --model deepseek-r1-distill-llama-8b --gpu 0
python3.11 paper.py nothinking --model deepseek-r1-distill-llama-8b --gpu 0
python3.11 paper.py tale --model deepseek-r1-distill-llama-8b --gpu 0
python3.11 paper.py deer --model deepseek-r1-distill-llama-8b --gpu 0
python3.11 paper.py cgrs --model deepseek-r1-distill-llama-8b --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-llama-8b --gpu 0

# QwQ-32B
python3.11 paper.py vanilla --model qwq-32b --gpu 0
python3.11 paper.py nothinking --model qwq-32b --gpu 0
python3.11 paper.py tale --model qwq-32b --gpu 0
python3.11 paper.py deer --model qwq-32b --gpu 0
python3.11 paper.py cgrs --model qwq-32b --gpu 0
python3.11 paper.py tree --model qwq-32b --gpu 0
```

<a name="paper-e2"></a>

### E2　动作消融（18 条）

每个模型运行 Always Suppress（`as`）和 50% 随机抑制（`random`）。对照所用的 Vanilla 和学习策略直接引用 E1 的同一批作答。

```bash
# Qwen3-4B
python3.11 paper.py as --model qwen3-4b --gpu 0
python3.11 paper.py random --model qwen3-4b --gpu 0

# Qwen3-8B
python3.11 paper.py as --model qwen3-8b --gpu 0
python3.11 paper.py random --model qwen3-8b --gpu 0

# Qwen3-14B
python3.11 paper.py as --model qwen3-14b --gpu 0
python3.11 paper.py random --model qwen3-14b --gpu 0

# Qwen3-32B
python3.11 paper.py as --model qwen3-32b --gpu 0
python3.11 paper.py random --model qwen3-32b --gpu 0

# DeepSeek-R1-Distill-Qwen-7B
python3.11 paper.py as --model deepseek-r1-distill-qwen-7b --gpu 0
python3.11 paper.py random --model deepseek-r1-distill-qwen-7b --gpu 0

# DeepSeek-R1-Distill-Qwen-14B
python3.11 paper.py as --model deepseek-r1-distill-qwen-14b --gpu 0
python3.11 paper.py random --model deepseek-r1-distill-qwen-14b --gpu 0

# DeepSeek-R1-Distill-Qwen-32B
python3.11 paper.py as --model deepseek-r1-distill-qwen-32b --gpu 0
python3.11 paper.py random --model deepseek-r1-distill-qwen-32b --gpu 0

# DeepSeek-R1-Distill-Llama-8B
python3.11 paper.py as --model deepseek-r1-distill-llama-8b --gpu 0
python3.11 paper.py random --model deepseek-r1-distill-llama-8b --gpu 0

# QwQ-32B
python3.11 paper.py as --model qwq-32b --gpu 0
python3.11 paper.py random --model qwq-32b --gpu 0
```

<a name="paper-e3"></a>

### E3　决策前输入消融（9 条）

三个指定骨干各运行 Cheap、PCA-32 Hidden 和 PCA-32 Hidden + Cheap。全维 Hidden 的参照取自 E1。建议先完成同骨干的 E1 采树，这三条命令可共用其归档，各自训练、选轮并评测。 每个骨干先启动的 PCA32 拟合任务会生成采树目录下的 `transforms/k3/pca32.npz` 和 `identity.json`。两臂读取同一份中心、投影基和尺度，允许任意启动顺序。跨机时需传送此目录。正式评测、E5 和 E6 在装入控制器前会重验训练清单、对应深度的视图及其逐题收据，并回放全部候选的验证评分。

```bash
# Qwen3-8B
python3.11 paper.py tree --model qwen3-8b --feature cheap --gpu 0
python3.11 paper.py tree --model qwen3-8b --feature pca32_hidden --gpu 0
python3.11 paper.py tree --model qwen3-8b --feature pca32_hidden_plus_cheap --gpu 0

# DeepSeek-R1-Distill-Qwen-7B
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --feature cheap --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --feature pca32_hidden --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --feature pca32_hidden_plus_cheap --gpu 0

# DeepSeek-R1-Distill-Llama-8B
python3.11 paper.py tree --model deepseek-r1-distill-llama-8b --feature cheap --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-llama-8b --feature pca32_hidden --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-llama-8b --feature pca32_hidden_plus_cheap --gpu 0
```

<a name="paper-e4"></a>

### E4　训练树深度消融（3 条）

仅 Qwen3-8B 运行 K1、K2、K4。三种深度与 E1 的 K3 均从同一份 K4 归档提取视图，每种新深度单独训练及评测。部署时均不限决策次数。

```bash
python3.11 paper.py tree --model qwen3-8b --depth 1 --gpu 0
python3.11 paper.py tree --model qwen3-8b --depth 2 --gpu 0
python3.11 paper.py tree --model qwen3-8b --depth 4 --gpu 0
```

<a name="paper-e5"></a>

### E5　抑制分数与单步反事实（2 条）

先准备对应骨干在 E1 选出的全维 Hidden K3 控制器和七份固定的 MATH 训练 parquet。每条命令完成该骨干的选点与三轮同前缀 A/S 配对。

```bash
python3.11 paper.py e5 --model qwen3-8b --gpu 0

python3.11 paper.py e5 --model deepseek-r1-distill-llama-8b --gpu 0
```

<a name="paper-e6"></a>

### E6　运行成本与时延（2 条）

先准备对应骨干在 E1 选出的全维 Hidden K3 控制器。每条命令在同一设备上依协议顺序测六种方法、两种并发度（1 和 8）、三轮，共 36 个区块，每块 50 题。请为计时安排无其他任务争用的 GPU。

```bash
python3.11 paper.py e6 --model qwen3-8b --gpu 0

python3.11 paper.py e6 --model qwen3-32b --gpu 0
```

E6 建议每个骨干整条执行上面的命令，断点后以相同参数续跑。协调机按实际计时窗口核对同一模型、负载、轮次内六个方法的次序。缺方法、顺序错误或窗口重叠时，保留原始成绩，不发布该轮换的可比均值。显存采样失败也会保留已完成的 50 题并注明监控异常；同一封存区块再次启动时不会重新生成。

### 汇总结果

将各站点的分片归集到同一 campaign 后，在协调主机执行以下命令。第一条查看进度，第二条核对分片并重建 E1–E6 报告。

```bash
python3.11 paper.py status
python3.11 paper.py report
```

### 已经在旧版运行的任务

新版使用新的 campaign 名称。旧版 `4d59102` 的基线可以在原检出、原 campaign 中用 `--repeat 1`、`--repeat 2`、`--repeat 3` 分别补齐缺轮。旧版执行 `python3.11 paper.py report` 后，在新版检出中运行下方命令，无需第四轮。

```bash
python3.11 scripts/paper_first_three.py /path/to/old/results/paper-v0.2/OLD_CAMPAIGN
```

命令只读旧版已核验的 E1 逐轮报告，将五种直接基线的三轮均值、五集宏平均和缺轮信息输出到终端。它不导入分片，不能代替原版的封存核验。ETCRC 的候选选择也已改为三轮，因此该命令排除旧控制器结果。请勿覆盖旧目录、删除版本锁或直接复用旧版任务清单。

## 分片、回传与汇总

输出默认写入 `results/paper-v0.2/$ETCRC_CAMPAIGN/`。可用 `--workspace /path/to/work` 或 `ETCRC_WORKSPACE` 更换根目录。`--memory 0.7` 表示单个进程可使用的整卡显存比例。下面展示拆开一个任务的方式。分片编号从 0 开始；多机分配**不重叠**的模型、方法、数据集、轮次或分片，同一科学任务使用相同的 campaign 和提交。

```bash
python3.11 paper.py collect --model qwen3-8b --gpu 0 --shard 0
# 汇齐同一模型全部 20 个采集分片后
python3.11 paper.py fit --model qwen3-8b
python3.11 paper.py validate --model qwen3-8b --gpu 0 --epoch 40 --repeat 1 --shard 0
# 所有候选、三轮、每轮四个验证分片归集后
python3.11 paper.py select --model qwen3-8b
python3.11 paper.py tree --test-only --model qwen3-8b --gpu 0 --dataset MATH500 --repeat 1 --shard 0
```

多站点静态分工也可以一条命令生成。清单列出可执行命令、分片、租约与尝试编号，生成清单不会提交任务。

```bash
python3.11 scripts/paper_assign.py --campaign "$ETCRC_CAMPAIGN" --sites site_a,site_b --stage test --output /tmp/etcrc-assign
```

五集规模依次为 MATH500 500、AMC23 40、AIME24 30、AIME25 30、GPQA_D 198。验收目标是 84 个唯一配置，正式五集共 201,096 个作答，另有 18,900 个验证作答。E2–E4 的引用不增加作答数。

外机将已封存分片导出成目录，保留原样传到获授权的存储。下面的例子使用 Vanilla 的 MATH500 第一片。多片可重复传入 `--include`。程序自动携带该分片实际使用的引擎与基线现场验收凭据。来自多台机器的分片可在同一 campaign 内按来源核验。交付一个获选控制器时可单独指定矩阵中的 `<controller_dir>/fit/selected.json`（路径相对 campaign 根目录）。导出会按训练矩阵补齐 500 题的训练视图、采树回执及所引用的原始轨迹与 Hidden，并包含权重、预处理、共享 PCA 变换（如适用）和验证分片。包可能接近整份物理采树归档。建议同一归档的多个控制器在同一包中导出，避免跨包重复复制。不要用 `git add -f results` 公开上传题面、参考答案或模型轨迹。

```bash
python3.11 paper.py export --bundle /tmp/etcrc-part-001 \
  --include E1_main/qwen3-8b/Qwen3-8B__Vanilla/test/MATH500/r01/shards/s0000
# 协调主机，使用相同提交和 ETCRC_CAMPAIGN
python3.11 paper.py import --bundle /path/to/etcrc-part-001
python3.11 paper.py report
```

`reports/E1/` 至 `reports/E6/` 保存结果与来源。E1–E4 的 `rounds.jsonl`、`datasets.jsonl`、`macro.jsonl` 分别记录逐轮、三轮均值和五集等权均值；`missing.jsonl` 指明未齐的配置，`refs.jsonl` 指回实际产物。调用账本中的重复输入以前缀长度及后缀无损存储，`runner.paper_cells.restore_calls` 可逐调用恢复完整输入、输出 ID 并核对摘要。[E5、E6 与外机交接细则](docs/paper-audits-and-delivery.md)说明断线恢复和冲突处理。

## 检验安装

```bash
PYTHONPATH=src:vendor .venv-eval/bin/python -m unittest discover -s tests -v
python3.11 paper.py plan --model qwen3-8b
```

可用以下两条命令检查真实 vLLM、采树拟合和基线分片回传。两条只运行合成题。第二条的 MODEL_DIR 指向安装时核验过的权重快照，模型名与快照应一致；显存比例按本机空余量调整。

```bash
PYTHONPATH=src:vendor .venv-eval/bin/python scripts/check_paper_tree_gpu.py --gpu 0 --memory 0.15
PYTHONPATH=src:vendor .venv-eval/bin/python scripts/check_paper_shard_gpu.py --model qwen3-8b --model-dir "$MODEL_DIR" --gpu 0 --memory 0.85
```

硬件冒烟命令见 `scripts/check_paper_gpu.py --help`。使用合成题验证实际 vLLM 调用及判分，输出放在正式 campaign 以外。[工程验证记录](docs/PAPER_V02_VERIFICATION.md)区分单元测试、实际权重推理和仍待在目标硬件上运行的实验。旧的实验包保留在[历史入口说明](docs/legacy-executors.md)。
