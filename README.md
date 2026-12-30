# ETCRC · 论文实验与动态阈值控制器

在新的 Linux GPU 主机上，用 `paper.py` 运行 **When Should a Reasoning Model Reconsider? Event-Triggered Counterfactual Reflection Control** 的实验。主方法用同一基础模型采集反事实树，从完整叶路径的效用训练一个读取全维 Hidden 的两层 MLP 和动态阈值，冻结后在五个数据集上评测。五集评测的每个配置运行三轮。

**为新控制器使用独立实验目录。** 沿用 optimization-v1 的模型、提示、训练和验证题单、解码预算和基线。E2 仅覆盖 Qwen3-4B 和 Qwen3-8B。下方示例显式设置新 campaign `paper02_etcrc_dynamic_v1`，避免与原有实验混用。已有模型权重和原始题库可以复用。

**统一判分**　训练树叶、验证选轮、五集测试、E5 的 S 续写和 E6 都通过同一个 [DEER 判分入口](src/runner/paper_grade.py) 调用独立的 `.venv-grade` 环境。E5 的 A 直接沿用本版 E1 的评分。训练按 MATH 规则读取完整可见作答，直接用判分结果作为路径奖励中的正确性标签。

**三轮平均**　验证选轮、五集测试、E5 配对和 E6 计时共用第 1、2、3 轮，引擎种子依次为 `2026103005`、`2026103006`、`2026103007`。默认命令自动跑齐三轮，单独指定 `--repeat` 时只可选 1、2、3（E5 和 E6 自动执行全部三轮，不接受 `--repeat`）。逐集平均要求三轮齐全，五集平均给每个数据集相同权重。采树和拟合次数不变。

**[新终端与续跑](#paper-shell)** · **[63 条生成命令](#paper-commands)** · [E5 只补跑抑制分支](#paper-e5) · [E6 独立计时](#paper-e6) · [旧任务如何续跑](#paper-resume)

**先跑常规实验，空卡时单独测 E6。** 选轮、E1–E4 和 E5 的 S 续写默认跨分片连续调度。同一配置、同一数据集和同一轮内，一题完成即从剩余题目中补位。例如第 1 题还在生成时，第 26 题就能开始。DeepSeek-R1-Distill-Qwen-7B 的主实验和其他模型一样可以并发。只有 E6 需要独占一张卡逐题计时。

**论文题单修订。** 本版保留旧的 `data/evaluation.jsonl`，论文入口使用 `data/evaluation.gpqa-options-v2.jsonl`。安装命令自动重建两版。GPQA-D 的 198 个正确选项已逐题核对官方文本，重新排列后 A/B/C/D 分别是 50/50/49/49。其余 600 道测试题逐字节保持不变。如原机尚未生成这版 GPQA-D 题单，下方 setup 会自动补齐。[GPQA-D 题单的历史修订记录](docs/PAPER_V02_AUDIT_FIXES.md)

## 在新主机上开始

需要可读取仓库的账号、Git、Linux x86_64、Python 3.11（含 venv）、支持锁定 CUDA 构建的 NVIDIA 驱动，以及有权访问的数据和模型。以下命令以单张卡运行 Qwen3-8B。每个实例在单卡上放下 BF16 权重和 32,768 上下文的 KV；32B 需要相应容量。部署在多机时，先约定相同的 Git 提交和 campaign 名称。

```bash
git clone --branch main --single-branch https://github.com/Ourovainth/ETCRC.git ETCRC-dynamic
cd ETCRC-dynamic
export ETCRC_CAMPAIGN=paper02_etcrc_dynamic_v1
bash setup_paper.sh --model qwen3-8b --gpu 0
python3.11 paper.py doctor --model qwen3-8b --gpu 0
```

检查通过后，仍用 `tree` 启动 ETCRC。两层 MLP、动态阈值、效用系数 `1/40960` 和三个候选的验证选轮均自动启用，无需新增参数。下方及各节的 0 都是物理卡号示例，使用卡 4 时把每条命令中的 `--gpu 0` 换为 `--gpu 4`。

```bash
python3.11 paper.py tree --model qwen3-8b --gpu 0
```

`setup_paper.sh` 安装带哈希的依赖、构建冻结题单、下载指定 revision 并核对文件内容。可用 `PYTHON=/path/to/python3.11` 指定解释器，已有完整权重时传 `--snapshot qwen3-8b=/path/to/snapshot`。`bash setup_paper.sh --help` 列出离线安装、数据准备和多模型选项。模型实际路径保存在 `configs/runtime.paper.<model>.local.json`。普通启动命令会自动使用安装好的环境。不要将环境、私有题面或大模型权重提交到代码库。

安装时用 `--gpu` 指定物理卡号或 UUID。安装检查及 `doctor --gpu` 会核对该卡的原生 BF16 能力，要求 SM80 或更新架构。若将题单放在独立磁盘，安装时传一次 `--data-dir /path/to/panels` 即可；同一检出的采树、拟合、选轮和汇总都会读取该位置。纯 CPU 协调机可执行 `bash setup_paper.sh --data-only --data-dir /path/to/panels` 记录本机路径，汇总控制器还需要已安装的评测依赖。单次覆盖依次优先采用命令行 `--data-dir`、环境变量 `ETCRC_DATA_DIR`、指定模型的本机配置和安装时登记的目录。

<details>
<summary>其他骨干如何安装？展开查看七个模型的完整准备命令</summary>

每台实验机只执行分配到的模型行，将 `--gpu 0` 换成该机实际使用的卡号。已在上一步安装 Qwen3-8B 的主机可跳过对应行。

```bash
bash setup_paper.sh --model qwen3-4b --gpu 0
bash setup_paper.sh --model qwen3-8b --gpu 0
bash setup_paper.sh --model qwen3-14b --gpu 0
bash setup_paper.sh --model qwen3-32b --gpu 0
bash setup_paper.sh --model deepseek-r1-distill-qwen-7b --gpu 0
bash setup_paper.sh --model deepseek-r1-distill-llama-8b --gpu 0
bash setup_paper.sh --model qwq-32b --gpu 0
```

</details>

`tree` 依次完成采集、CPU 训练、在线选轮、冻结和五集测试。主方法默认 K3。Qwen3-8B 仍从 K4 物理归档取 K3 视图。DeepSeek-R1-Distill-Qwen-7B 的 E4 单独采集 K5，不影响 E1、E3 的 K3 归档。

- **训练。** 在固定的 500 道 MATH 训练题上采树。无触发题保留采集记录，只有有根的题进入目标。每条叶路径的效用为 `U = R − L_remaining / 40960`，其中 R 为 0 或 1。按路径概率求期望，再在题内对根、在题间对有效题等权平均。对事件发生前的全维 Hidden 做训练集逐维标准化，用 `Linear(d, 16) → Tanh → Linear(16, 1)` 输出分数 s。
- **动态阈值。** 以题为单位做五折交叉拟合，种子为 `2026110401`。同题的所有节点和路径归在同一折。每个候选都用该轮的折外分数与训练路径效用拟合自己的阈值，阈值参数用 AdamW 更新 160 步。输入包括已生成步数除以 9830、候选与最佳非 SR18 替代词的 logit 差及前 128 个位置的触发次数（后二者取 log1p），以及四维触发词族独热编码。七维输入按训练统计量标准化并截断到 [−4, 4] 得到 z。阈值偏移 `t = 2 tanh((w·z + b) / 2)`，损失对 t 的均方加入权重为 `0.0001` 的惩罚。
- **验证选轮。** 对每个模型和配置，用独立的 100 道验证题分别评估第 40、160、600 轮的 MLP 和配套阈值，每个候选跑三轮。按 `40960 × 总答对数 − 总生成 Token` 选最大者，同分优先较早轮次。每个候选都有 300 条记录，因此该顺序与平均效用一致。测试集不参与程序选轮。
- **部署。** 冻结胜出轮次的完整控制器。每个合法事件使用 `p_S = sigmoid(s − t)`，仅在 `p_S > 0.5` 且存在合法替代词时执行 Suppress。控制器不输入剩余决策次数 h，部署时不限决策次数。

在生成命令后加 `--background` 可断开终端，命令会打印 PID 和日志位置。重启后在同一 campaign 下用相同参数续跑。每道题完成后立即写入原分片，最多 25 题一片。片内题目齐备后按原题序判分、核验并封存，常规评测同时继续生成后面的题。已封存的分片核验后跳过，未封存的分片复用已落盘的答案。判分失败只需重判缺失或失效的评分。中断时仍在生成的题会重新生成。

### 判分和恢复

训练和评测都以同一方式去除特殊 Token，将可见文本交给 DEER 提取答案和判断等价性。保留 DEER 的百分数换算及答案提取规则，例如数值 7 和 700 可能判为等价。判分器不会另加 EOS、思考闭合或完整答案框等正确性条件。预定义的基线置信失败仍计为错误。LaTeX 的 `\;` 作为间距处理，普通分号和其他受保护内容仍需复核。

出现待复核答案后，程序会保留已生成的轨迹，继续处理本阶段的其他题或分片，最后以非零状态列出缺项。未完成的树和分片不能用于拟合、选轮或出表。请在生成该条记录的主机、同一提交和 campaign 下处理。

```bash
# 列出需要人工核对的预测、参考答案和复核 ID
python3.11 paper.py review

# 对照原作答后，填入上一步的 ID、实际判断（0 或 1）和依据
python3.11 paper.py review --review-id "$REVIEW_ID" --correct "$CORRECT" --reason "$REASON"
```

复核决定与题号、参考答案、可见作答哈希及判分版本绑定，写入后不可覆盖。提交决定后，重新执行原实验命令，已完成的生成会复用。判分进程超时或退出时请检查分片的 `errors.jsonl` 或采树目录中的 `pending_grade.json`，修复环境后执行原命令重判。这类运行错误不能人工记分。

首次运行前可用以下命令检查任务、目录和基线适配。

```bash
python3.11 paper.py plan --model qwen3-8b --method tree
python3.11 paper.py status
python3.11 paper.py fidelity --model qwen3-8b --method deer --gpu 0
```

## 实验与公共配置

### 训练、验证与测试

从 [MATH 的七个训练分科](configs/data_sources.json)读取 `level` 字段。按源文件和行号分配固定 ID，在每个 Level 内按种子 `20261223` 和 ID 的稳定摘要排序，无放回抽取。训练和验证各有 60% 的 Level 4–5 题。保留可提取参考答案的样本，不运行参考模型，也不用作答正误或生成长度筛选。

| 集合 | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| 训练 | 50 | 50 | 100 | 125 | 175 | 500 |
| 验证 | 10 | 10 | 20 | 25 | 35 | 100 |

`setup_paper.sh` 在 `data/collection.optimization-v1.jsonl` 生成独立题单。先排除五集测试中的题目，再在训练和验证之间去重。安装和运行时都检查 ID、规范化题干、各档数量及题单校验和。规范化处理常见数学排版、空白与标点，范围见[抽样代码](src/runner/paper_panels.py)。校验不依赖同一道题在不同来源中的 ID 相同。测试题只用于排重和最终评测。

### 模型与推理

每个模型均使用自己的固定权重、原生模板、Tokenizer、EOS 和 Trigger ID 映射，见[七个模型配置](configs/paper/models.json)和[逐词形审计](configs/paper/references/sr18_trigger_map_2026-12-11.csv)。支持的参数如下。

| 系列 | `--model` |
|---|---|
| Qwen3 | `qwen3-4b`、`qwen3-8b`、`qwen3-14b`、`qwen3-32b` |
| DeepSeek-R1-Distill-Qwen | `deepseek-r1-distill-qwen-7b` |
| DeepSeek-R1-Distill-Llama、QwQ | `deepseek-r1-distill-llama-8b`、`qwq-32b` |

所有主序列均使用 vLLM、BF16 和贪心解码，最大上下文为 32,768。训练树的主干、分支及尾续写，验证选轮和 E1–E6 均遵循[同一转回答规则](src/runner/paper_transition.py)。

1. **思考**。主生成上限为 16,384，思考最多占 9,830 个实际生成的 Token。树分支和 E5 的继承前缀占用原有额度。ETCRC、AS 和 Random 只在思考段检测 SR18。Suppress 在提交前屏蔽整个集合再选剩余最高 logit，Random 在每个合法事件独立以 0.5 概率请求抑制。
2. **转回答**。自然产生 `</think>`、思考中遇到 EOS、用完思考预算或 DEER 达到提前退出条件后，保留原提示和思考内容，统一用 `\n</think>\n\n` 收尾，启动一次回答请求。去掉末尾重复换行，不追加引导语。思考中遇到 EOS 仍会作答，覆盖 QwQ-32B 等全部骨干。
3. **计费**。若已生成 `n` 个主思考 Token，回答最多生成 `16384 − n` 个，直至 EOS 或总预算耗尽。用满思考额度后仍有 6,554 个回答 Token。已采样的结束标记计入 `n`，预填的分隔符只计输入。合计费用为 `G_main + G_probe + G_estimate`，包含全部实际试答与预算估算。`output_ids` 只存生成 ID，`text` 和判分输入按两阶段重建。

同一骨干、同一道题的 Vanilla、ETCRC、动作消融、DEER 和 CGRS 采用相同的初始提示 ID。CGRS 取消额外起始指令，保留双换行试答和作者概率门。DEER 取消提前 50 Token 的额度缓冲，保留置信度早退。NoThinking 直接预填完成思考的短句，只有一次回答调用。TALE-EP 先以最多 1,024 个 Token 估算预算，再带软预算提示解题，解析到 `[[0]]` 或解析失败得到 `-1` 时都继续解题。

[基线适配说明](configs/paper/BASELINE_FIDELITY.md)列出每项保留机制和统一设置。七个模型对应的 35 份[参考验收记录](release/fidelity)用于现场核验。每个模型与基线的现场 CPU 样例记录保存到 campaign 的 `release/fidelity/`。

| 实验 | 范围和启动方式 | 主要产物（相对 campaign 根） |
|---|---|---|
| E1 主实验 | 7 个模型各运行 `tree`、`vanilla`、`nothinking`、`tale`、`deer`、`cgrs` | `E1_main/` |
| E2 动作消融 | Qwen3-4B、Qwen3-8B 各运行 `as` 和 `random`。Vanilla 与主方法引用 E1 | `E2_actions/` |
| E3 输入消融 | Qwen3-8B、Distill-Qwen-7B、Distill-Llama-8B。分别运行 `tree --feature cheap`、`pca32_hidden`、`pca32_hidden_plus_cheap`；全维 Hidden 引用 E1 | `E3_features/` |
| E4 训练深度 | DeepSeek-R1-Distill-Qwen-7B，`tree --e4 --depth 1` 至 `5`。五组均使用全维 Hidden，无 h 输入，在线决策次数不限 | `E4_depth/` |
| E5 单步干预 | R1-Distill-Qwen-7B 和 R1-Distill-Llama-8B 分别检查 MATH500 全部 500 题，每道合格题取一个前缀。A 直接沿用 E1 Vanilla，S 只干预一次，随后恢复 Vanilla | `E5_score/`、`reports/E5/` |
| E6 推理效率 | DeepSeek-R1-Distill-Qwen-7B 的 Vanilla、ETCRC 在同一张独占卡上各跑全部 30 道 AIME24 和 40 道 AMC23，共三轮取平均 | `E6_timing/`、`reports/E6/standalone/` |

采集和事件策略默认最多同时处理 8 题，DEER/CGRS 默认 4 题。可以用 `--batch-size` 调整普通评测。E6 固定并发为 1。分片大小只决定归档和分工粒度，普通任务的并发上限由 `--batch-size` 决定。不同批次可能有浮点差异。公开协议及全部任务组合见[科学配置](configs/paper/protocol.json)、[主矩阵](configs/paper/RUN_MATRIX.csv)、[辅助矩阵](configs/paper/AUXILIARY_MATRIX.csv)。

<a name="paper-shell"></a>

### 新终端与续跑

在每台机器的新终端、作业脚本或 tmux 窗口中，进入新版仓库根目录，设置与首次运行相同的 campaign。以下命令只查看配置和输出路径，不会启动推理。

```bash
export ETCRC_CAMPAIGN=paper02_etcrc_dynamic_v1
python3.11 paper.py plan --model qwen3-14b --method tree
```

核对输出的 `campaign` 路径以 `results/paper-v0.2/paper02_etcrc_dynamic_v1` 结尾。若首次运行用了自定义名称或 `ETCRC_WORKSPACE`，请沿用原值。**省略 `--campaign` 且未设置 `ETCRC_CAMPAIGN` 时，程序仍会使用旧名称 `paper02_optimization_v1`。** 新旧版本的控制器和版本锁不能混用。

也可以在单条命令中用 `--campaign` 指定目录名，优先级高于环境变量。例如，已安装 Qwen3-14B 后，可在卡 4 上启动或续跑该模型的 E1 主方法。

```bash
python3.11 paper.py tree --model qwen3-14b --gpu 4 --campaign paper02_etcrc_dynamic_v1
```

运行期间可在另一个终端进入同一仓库，查询这组实验的进度。

```bash
python3.11 paper.py status --campaign paper02_etcrc_dynamic_v1
```

<a name="paper-commands"></a>

## 全部正式实验命令

下列 **63 条**生成命令覆盖 60 个五集配置、两个 E5 模型和一项独立 E6 计时。E1–E4 每条命令完成五集三轮。E5 每条命令最多新增 1,500 条 S 续写。E6 新增 420 条计时作答。请先在[当前终端设置同一组实验的 `ETCRC_CAMPAIGN`](#paper-shell)，再按分工复制对应行。示例中的 `--gpu` 可替换成实际卡号。同一卡上逐条执行。

[E1 主实验（42）](#paper-e1) · [E2 动作消融（4）](#paper-e2) · [E3 决策前输入消融（9）](#paper-e3) · [E4 训练树深度消融（5）](#paper-e4) · [E5 抑制分数与单步反事实（2）](#paper-e5) · [E6 独立计时（1）](#paper-e6)

<a name="paper-e1"></a>

### E1　主实验（42 条）

每个模型有六条独立命令。
`tree` 负责该模型的全维 Hidden K3 主策略，包含采集、训练、候选验证、冻结和五集评测。其余五种方法直接评测。所有方法均按普通并发运行，可以按模型、方法、数据集、轮次或分片分工。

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

### E2　动作消融（4 条）

仅以下两个模型运行 Always Suppress（`as`）和 50% 随机抑制（`random`）。对照所用的 Vanilla 和 ETCRC 直接引用同一 campaign 的 E1 作答。E2 沿用 E1 的模型版本、题单、三轮种子、解码预算和判分规则。若之前的 campaign 已锁定旧矩阵，请为新矩阵另设名称。

```bash
# Qwen3-4B
python3.11 paper.py as --model qwen3-4b --gpu 0
python3.11 paper.py random --model qwen3-4b --gpu 0

# Qwen3-8B
python3.11 paper.py as --model qwen3-8b --gpu 0
python3.11 paper.py random --model qwen3-8b --gpu 0
```

<a name="paper-e3"></a>

### E3　决策前输入消融（9 条）

三个指定骨干各运行 Cheap、PCA-32 Hidden 和 PCA-32 Hidden + Cheap。全维 Hidden 的参照取自 E1。各组只替换 MLP 的输入特征，使用相同的动态阈值特征和学习规则。建议先完成同骨干的 E1 采树，这三条命令可共用其归档，各自训练、选轮并评测。 每个骨干先启动的 PCA32 拟合任务会生成采树目录下的 `transforms/k3/pca32.npz` 和 `identity.json`。两臂读取同一份中心、投影基和尺度，允许任意启动顺序。跨机时需传送此目录。正式评测、E5 和 E6 在装入控制器前会重验训练清单、对应深度的视图及其逐题收据，并回放全部候选的验证评分。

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

### E4　训练树深度消融（5 条）

仅在 DeepSeek-R1-Distill-Qwen-7B 上比较 K1–K5。五组共用 `collection/deepseek-r1-distill-qwen-7b/k5` 下的 500 题训练树，每组提取对应深度的视图，独立训练、验证选轮并评测五集三轮。控制器、效用、解码预算和题单与 E1 相同，在线决策次数不限。

**E4 的 K3 也要带 `--e4`。** 省略该标记的默认 K3 仍指向 E1。E4 以自己的 K3 为对照，控制器和结果单独保存。新版本请使用新的 campaign，五条命令共用该名称。首次运行会采集 K5，建议在采集完成后再并行运行不同深度。

```bash
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --e4 --depth 1 --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --e4 --depth 2 --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --e4 --depth 3 --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --e4 --depth 4 --gpu 0
python3.11 paper.py tree --model deepseek-r1-distill-qwen-7b --e4 --depth 5 --gpu 0
```

分阶段执行时，使用 `collect --model deepseek-r1-distill-qwen-7b --e4 --depth 5` 采集一次，可按 `--shards` 分配互不重叠的分片。在 `fit`、`validate`、`select` 和 `tree --test-only` 中保留 `--e4` 并指定各自的 `--depth`。

要对齐本次 7B 主实验在 A800 80GB 上的运行参数，先用 `collect` 加 `--batch-size 32 --memory 0.85` 完成全部采树，再给上面五条 `tree` 命令各加 `--batch-size 48 --memory 0.95`。单条 `tree` 命令中的并发和显存参数会应用于所有尚未完成的 GPU 阶段。其他硬件可按显存调整。

<a name="paper-e5"></a>

### E5　抑制分数与单步反事实（2 条）

**前置条件**为本模型冻结的全维 Hidden K3 控制器，以及 MATH500 上三轮完整的 E1 Vanilla 分片和评分。两者齐备后即可启动，不需要等其他基线，也无需另备训练题池。

每个模型按[固定题序](configs/paper/panels/e5_pool.csv)检查 MATH500 全部 500 题，纳入所有合格题。没有三轮共同合法触发位置的题目计入缺口，不做替补。每题用预设种子选一个三轮前缀和候选词均相同的触发位置。选点不看分数或正误。原解答及评分即 A。S 在候选词提交前用冻结控制器打分，强制抑制一次，后续全部允许。两支都受同一个 16,384 总预算和第 9,830 步思考边界约束，前缀不重复计费。

```bash
python3.11 paper.py e5 --model deepseek-r1-distill-qwen-7b --gpu 0

python3.11 paper.py e5 --model deepseek-r1-distill-llama-8b --gpu 0
```

选点时，若 E1 已计算替代词，三轮必须有同一合法替代词，S 首词也必须与之相同。本版 E5 只读取 E1 的 Vanilla。E6 独立计时的 Vanilla 跳过替代词计算，不能作为 E5 的来源。每次重放都从封存前缀还原绝对步数、触发历史和词族，用保存的候选与替代词 logits、Hidden 及冻结控制器复算阈值和分数，绝对误差上限为 `1e-5`。同一前缀三轮的 S 首词和分箱必须一致，分数相对首轮的绝对差不超过 `1e-4`。分箱使用首轮 `p_S`，逐轮实值另存为 `replay_p_S`。检查在作答写入前和汇总时各执行一次。遇到漂移可用原命令加 `--batch-size 1` 重试，保留已通过的作答和原选点。

运行 `paper.py report` 后，`reports/E5/pairs.jsonl` 保存逐轮配对。`summary.json` 按 [0, .25]、(.25, .50]、(.50, .75]、(.75, 1] 统计不同前缀数、仅 A 正确与仅 S 正确的比例、双正确配对数，以及双正确时 A 减 S 的平均续写 token 数。比例字段在 0 到 1 之间，制表时转为百分数。空分箱没有估计值。

<a name="paper-e6"></a>

### E6　推理效率（独立运行 1 条）

先在同一版本的 campaign 中冻结 DeepSeek-R1-Distill-Qwen-7B 的 E1 `full_hidden` K3 主控制器，随后选择一张空闲 GPU。无需等 E1 五集测试完成。Vanilla、ETCRC 使用相同的[固定题单](configs/paper/panels/e6_timing.csv)，按 E1 冻结题序先跑全部 30 道 AIME24，再跑全部 40 道 AMC23。一条命令自动跑完三轮，依次使用 E1 引擎种子 `2026103005`、`2026103006`、`2026103007`。每轮先跑 Vanilla，再跑 ETCRC，三轮共用同一份冻结控制器。共 `(30 + 40) × 2 × 3 = 420` 条计时作答，不含预热题。

```bash
# 仅在 GPU 4 空闲且可独占时运行。中断后在原主机、原物理卡上重复该命令
python3.11 paper.py e6 --gpu 4
```

E6 在同一张独占卡上以并发 1 运行。每轮用对应种子新建引擎，加载前检查 GPU 是否空闲，每种方法在该轮首次计时前单独预热。每道题先清空前缀缓存，核对首个主请求的 `num_cached_tokens` 为整数 0，并在计时前后检查 GPU 进程。计时包含策略、主回答和全部辅助调用，模型加载、预热、写盘和判分在计时区间外。同题内的后续调用可复用缓存。重启后会重新预热需要补题的方法。

`E6_timing/deepseek-r1-distill-qwen-7b/` 独立保存原始作答和设备记录。执行成功后自动生成 `reports/E6/standalone/`。以下两条命令用于 CPU 复核和绘图，第一条不会启动推理，缺件时返回失败。绘图需要 Matplotlib 3.8 或更新版本。

```bash
python3.11 paper.py e6
python3.11 scripts/plot_inference_efficiency.py --report "${ETCRC_WORKSPACE:-.}/results/paper-v0.2/${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}/reports/E6/standalone" --output etcrc-efficiency.pdf
```

`requests.jsonl` 保留每题、每轮的原始记录和引擎种子。三轮齐全后，先对同一方法、同一道题的耗时和总生成 token 数分别取三轮算术平均，再对每个数据集内的题目等权平均。`means.json` 给出 4 组均值。`paired_speedups.jsonl` 在 AIME24 上按题配对，共 30 个点。横轴为 Vanilla 的三轮平均 token 数除以 ETCRC 的三轮平均 token 数，纵轴为同方向的三轮平均耗时之比。两个轴均大于 1 时表示生成更短且更快。散点低于虚线表示实际时间收益小于 token 数所预示的收益。仅排版时，可用 `--placeholder` 代替 `--report 路径` 生成空图。

### 汇总结果

将各站点的分片归集到同一 campaign 后，在协调主机执行以下命令。第一条查看进度，第二条核对分片并重建 E1–E5 报告及离线开销记录。E6 未开始或尚未完成都不会阻塞此步骤。

```bash
python3.11 paper.py status
python3.11 paper.py report
```

E1–E4 的 `rounds.jsonl`、`datasets.jsonl` 和 `macro.jsonl` 均提供 `utility`。逐题计算 `U = R − L / 40960`，L 计入主生成、试答和预算估算的全部生成 Token。等价地，按 `accuracy_pct / 100 − total_tokens_per_question / 40960` 计算各组平均效用，五个数据集等权。

E1–E4 的 `datasets.jsonl` 和 `macro.jsonl` 直接提供论文的 `compression_rate_pct`。逐集 CR 为 100 × 方法平均生成量 / 同骨干 Vanilla 平均生成量，宏平均对五个数据集的 CR 取等权平均。原有 `vanilla_tokens_saved_pct` 表示节省百分比。例如从 10,000 缩短到 6,000 时，CR 为 60%，节省 40%。缺少完整 Vanilla 对照时两项都为 `null`。

<a name="paper-resume"></a>

### 已经在旧版运行的任务

让原进程和排队脚本在原检出、原版本锁和原 campaign 下继续。为动态阈值控制器另建目录并显式设置新的 `ETCRC_CAMPAIGN`。如已设置 `ETCRC_WORKSPACE` 或 `ETCRC_DATA_DIR`，先确认目标目录和本机环境。

新协议会核验归档效用分母、模型结构、动态阈值和全部候选验证记录。旧控制器、旧树标签和旧版本锁不能直接混用。相同版本和 campaign 内可按原命令断点续跑，程序自动跳过已核验分片并恢复逐题缓存。分发到不同机器时使用同一提交、同一新版 campaign，重新生成任务清单。

## 分片、回传与汇总

输出默认写入 `results/paper-v0.2/$ETCRC_CAMPAIGN/`。可用 `--workspace /path/to/work` 或 `ETCRC_WORKSPACE` 更换根目录。`--memory 0.7` 表示单个进程可使用的整卡显存比例。**整组运行时省略分片参数**，调度器自动跨片补题。分片编号从 0 开始。`--shard 0` 只补第一片，`--shards 0,2,4` 在指定的三片内连续调度。多机各自负责不重叠的模型、方法、数据集、轮次或分片，同一科学任务使用相同的 campaign 和提交。

```bash
python3.11 paper.py collect --model qwen3-8b --gpu 0 --shard 0
# 汇齐同一模型全部 20 个采集分片后
python3.11 paper.py fit --model qwen3-8b
python3.11 paper.py validate --model qwen3-8b --gpu 0 --epoch 40 --repeat 1 --shard 0
# 所有候选、三轮、每轮四个验证分片归集后
python3.11 paper.py select --model qwen3-8b
python3.11 paper.py tree --test-only --model qwen3-8b --gpu 0 --dataset MATH500 --repeat 1 --shards 0,2,4
```

多站点可生成静态分工清单。`test`、`validation`、`collect` 对应五集测试、验证和采树。清单只列出命令、分片和租约，不会提交任务。E6 单独排期，所有普通分片均可按站点分配。

```bash
python3.11 scripts/paper_assign.py --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}" --sites site_a,site_b --stage test --output /tmp/etcrc-assign
```

示例在 `$ETCRC_CAMPAIGN/test/all-models/attempt-0001/` 下同时生成逐片清单 `site_a.jsonl` 和合并清单 `streams/site_a.jsonl`。推荐执行后者的 `argv`，按本机资源指定 `--gpu` 和 `--batch-size`。每行只包含本站同一任务的分片及对应的 `lease_ids`。两份清单覆盖同一批题，**只执行其中一份**。旧清单继续按原站点分工执行。重新分配前先确认原租约已结束，使用新的 `--attempt` 编号，避免覆盖旧清单。

五集规模依次为 MATH500 500、AMC23 40、AIME24 30、AIME25 30、GPQA_D 198。验收目标是 60 个唯一配置，正式五集共 143,640 条作答，另有 18,900 条验证作答。E2、E3 的引用不增加作答数。E5 最多另生成 3,000 条续写，E6 另生成 420 条计时作答。

外机将已封存分片导出成目录，保留原样传到获授权的存储。下面的例子使用 Vanilla 的 MATH500 第一片。多片可重复传入 `--include`。程序自动携带该分片实际使用的引擎与基线现场验收凭据。来自多台机器的分片可在同一 campaign 内按来源核验。交付一个获选控制器时可单独指定矩阵中的 `<controller_dir>/fit/selected.json`（路径相对 campaign 根目录）。导出会按训练矩阵补齐 500 题的训练视图、采树回执及所引用的原始轨迹与 Hidden，并包含权重、预处理、共享 PCA 变换（如适用）和验证分片。包可能接近整份物理采树归档。建议同一归档的多个控制器在同一包中导出，避免跨包重复复制。不要用 `git add -f results` 公开上传题面、参考答案或模型轨迹。

```bash
python3.11 paper.py export --bundle /tmp/etcrc-part-001 \
  --include E1_main/qwen3-8b/Qwen3-8B__Vanilla/test/MATH500/r01/shards/s0000
# 协调主机，使用相同提交和 ETCRC_CAMPAIGN
python3.11 paper.py import --bundle /path/to/etcrc-part-001
python3.11 paper.py report
```

`reports/E1/` 至 `reports/E6/` 保存结果与来源。E1–E4 的 `rounds.jsonl`、`datasets.jsonl`、`macro.jsonl` 分别记录逐轮、三轮均值和五集等权均值；`missing.jsonl` 指明未齐的配置，`refs.jsonl` 指回实际产物。调用账本中的重复输入以前缀长度及后缀无损存储，`runner.paper_cells.restore_calls` 可逐调用恢复完整输入、输出 ID 并核对摘要。[E5、E6 与外机交接细则](docs/paper-audits-and-delivery.md)说明断线恢复和冲突处理。

逐题记录的 `transition_reason` 分为自然结束 `natural`、思考中遇到 EOS 的 `thinking_eos`、预算用尽 `budget` 和 DEER 提前退出 `early_exit`。`thinking_tokens` 与 `answer_tokens` 记录两段的实际生成量。E5 的 `thinking_tokens` 包含继承前缀，`G_main` 只收取新增部分。TALE-EP 汇总另列 `estimate_parse_success_rate`、`estimate_parse_failure_rate`、`estimate_limit_hit_rate` 和 `G_estimate`，达到上限且未产生 EOS 记为触顶。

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

硬件冒烟命令见 `scripts/check_paper_gpu.py --help`。使用合成题验证实际 vLLM 调用及判分，输出放在正式 campaign 以外。[历史版本的工程验证记录](docs/PAPER_V02_VERIFICATION.md)区分单元测试、实际权重推理和仍待在目标硬件上运行的实验。旧的实验包保留在[历史入口说明](docs/legacy-executors.md)。
