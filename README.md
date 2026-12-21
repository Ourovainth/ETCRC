# ETCRC · 论文实验 v0.2

在新的 Linux GPU 主机上，用 `paper.py` 运行 **When Should a Reasoning Model Reconsider? Event-Triggered Counterfactual Reflection Control** 的实验。主方法用同一基础模型采集反事实树，从完整叶路径的效用训练一个全维 Hidden 线性控制器，冻结后在五个数据集上评测。每种在线配置运行三轮。

**统一判分**　从 `paper02_deer` 开始，训练树叶、验证选轮、五集测试和 E5 的 S 续写都通过同一个 [DEER 判分入口](src/runner/paper_grade.py) 调用独立的 `.venv-grade` 环境。E5 的 A 直接沿用 E1 评分，E6 只读 E1 计时。训练按 MATH 规则读取完整可见作答，直接用判分结果作为路径奖励中的正确性标签。自然生成与在线评测的思考预算仍按各自协议执行。

**三轮平均**　验证选轮、五集测试、E5 配对和 E6 计时共用第 1、2、3 轮，引擎种子依次为 `2026103005`、`2026103006`、`2026103007`。默认命令自动跑齐三轮，单独指定 `--repeat` 时只可选 1、2、3（E5 自动执行全部三轮）。逐集平均要求三轮齐全，五集平均给每个数据集相同权重。采树和拟合次数不变。

**[86 条生成命令](#paper-commands)** · [E5 只补跑抑制分支](#paper-e5) · [E6 在主实验中计时](#paper-e6)

**先安排计时用的 GPU。** 在同一台主机的同一张独占卡上，依次运行 Qwen3-8B 的 `vanilla`、`cgrs` 和 `tree` 主配置。程序在 MATH500、AMC23 上自动切换到单请求，保存三轮作答和耗时。其他模型、方法和数据集可以照常分卡并行。E5 复用其中的 Vanilla 轨迹，另一个骨干使用自己的 Vanilla 轨迹。

**论文题单修订。** 本版保留旧的 `data/evaluation.jsonl`，论文入口使用 `data/evaluation.gpqa-options-v2.jsonl`。安装命令自动重建两版。GPQA-D 的 198 个正确选项已逐题核对官方文本，重新排列后 A/B/C/D 分别是 50/50/49/49。其余 600 道测试题逐字节保持不变。升级已有主机请拉取本版，重新执行下方 setup（已有权重可复用）并使用新的 campaign 名称；不要向旧 campaign 续写。[修订依据、验证办法和复用范围](docs/PAPER_V02_AUDIT_FIXES.md)

## 在新主机上开始

需要可读取仓库的账号、Git、Linux x86_64、Python 3.11（含 venv）、支持锁定 CUDA 构建的 NVIDIA 驱动，以及有权访问的数据和模型。以下命令以单张卡运行 Qwen3-8B。每个实例在单卡上放下 BF16 权重和 32,768 上下文的 KV；32B 需要相应容量。部署在多机时，先约定相同的 Git 提交和 campaign 名称。

```bash
git clone --branch main https://github.com/Ourovainth/ETCRC.git
cd ETCRC
export ETCRC_CAMPAIGN=paper02_deer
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

在下方任一生成命令后加 `--background` 可断开终端，命令会打印 PID 和日志位置。机器重启后在原提交、原 campaign 下用相同参数续跑。E1–E5 按题缓存，每 25 题核验封片。判分失败时保留生成结果，只重判缺失或失效的评分。计时题重启后仍用原卡，程序重新预热并补齐未完成的请求。采树归档与原 campaign、代码版本和引擎绑定。请把旧结果留在原目录。

### 判分和恢复

训练和评测都以同一方式去除特殊 Token，将可见文本交给 DEER 提取答案和判断等价性。保留 DEER 的百分数换算及答案提取规则，例如数值 7 和 700 可能判为等价。训练端不再单独要求 EOS、思考闭合或完整答案框。预定义的基线置信失败仍计为错误。LaTeX 的 `\;` 作为间距处理，普通分号和其他受保护内容仍需复核。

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

每个模型均使用自己的固定权重、原生模板、Tokenizer、EOS 和 Trigger ID 映射，见[九个模型配置](configs/paper/models.json)和[逐词形审计](configs/paper/references/sr18_trigger_map_2026-12-11.csv)。支持的参数如下。

| 系列 | `--model` |
|---|---|
| Qwen3 | `qwen3-4b`、`qwen3-8b`、`qwen3-14b`、`qwen3-32b` |
| DeepSeek-R1-Distill-Qwen | `deepseek-r1-distill-qwen-7b`、`deepseek-r1-distill-qwen-14b`、`deepseek-r1-distill-qwen-32b` |
| DeepSeek-R1-Distill-Llama、QwQ | `deepseek-r1-distill-llama-8b`、`qwq-32b` |

所有主序列使用 vLLM、BF16、贪心、B16384。**训练采树**允许在总预算内自然结束思考。**验证、五集评测、E5 和 E6** 共享在线配置 `think_ratio=0.6`，E5 的已有前缀计入原预算。ETCRC、AS 和 Random 在思考段内按各模型映射得到的 SR18 判定；Suppress 在提交前屏蔽完整集合再取剩余最高 logit。Random 在每个合法事件独立抛公平硬币。DEER、CGRS 保留各自的触发、门控、试答、转段和提前结束机制。TALE-EP 的 `[[0]]` 与解析失败得到的 `-1` 均继续进入解答。NoThinking 使用 Ma 的预填充前缀，一次解答。主表计费包括主回答、全部试答和预算估算。[基线适配说明](configs/paper/BASELINE_FIDELITY.md)列出每项保留机制和覆盖参数。45 份随包的[参考验收记录](release/fidelity)可用于检查。每个模型与基线的现场 CPU 样例记录保存到 campaign 的 `release/fidelity/`。

| 实验 | 范围和启动方式 | 主要产物（相对 campaign 根） |
|---|---|---|
| E1 主实验 | 9 模型；`tree`、`vanilla`、`nothinking`、`tale`、`deer`、`cgrs` | `E1_main/` |
| E2 动作消融 | 9 模型；`as`、`random`。Vanilla 与主方法引用 E1 | `E2_actions/` |
| E3 输入消融 | Qwen3-8B、Distill-Qwen-7B、Distill-Llama-8B。分别运行 `tree --feature cheap`、`pca32_hidden`、`pca32_hidden_plus_cheap`；全维 Hidden 引用 E1 | `E3_features/` |
| E4 训练深度 | Qwen3-8B；`tree --depth 1`、`2`、`4`，K3 引用 E1。均无 h 且在线决策次数不限 | `E4_depth/` |
| E5 单步干预 | Qwen3-8B 和 Distill-Llama-8B 各取至多 100 个 MATH500 前缀。A 直接沿用 E1 Vanilla，S 只干预一次，随后恢复 Vanilla | `E5_score/`、`reports/E5/` |
| E6 推理效率 | E1 同步记录 Qwen3-8B 的 Vanilla、CGRS、ETCRC 在 MATH500 和 AMC23 上的单请求耗时。汇总无需 GPU | `E1_main/`、`reports/E6/` |

采集和事件策略默认最多同时处理 8 题，DEER/CGRS 默认 4 题。可以用 `--batch-size` 调整普通评测。上述六个计时组合始终逐题运行，验证和消融沿用原并发设置。不同批次可能有浮点差异。公开协议及全部任务组合见[科学配置](configs/paper/protocol.json)、[主矩阵](configs/paper/RUN_MATRIX.csv)、[辅助矩阵](configs/paper/AUXILIARY_MATRIX.csv)。

<a name="paper-commands"></a>

## 全部正式实验命令

下列 **86 条**覆盖 84 个五集配置和两个 E5 模型。E1–E4 每条命令完成五集三轮。E5 每条命令最多新增 300 条 S 续写。E6 直接从 E1 汇总，无需启动新的推理任务。各站点设置相同的 `ETCRC_CAMPAIGN`，按分工复制对应行。示例中的 `--gpu 0` 可替换成实际卡号。同一卡上逐条执行。

[E1 主实验（54）](#paper-e1) · [E2 动作消融（18）](#paper-e2) · [E3 决策前输入消融（9）](#paper-e3) · [E4 训练树深度消融（3）](#paper-e4) · [E5 抑制分数与单步反事实（2）](#paper-e5) · [E6 推理效率（复用 E1）](#paper-e6)

<a name="paper-e1"></a>

### E1　主实验（54 条）

每个模型有六条独立命令。
`tree` 负责该模型的全维 Hidden K3 主策略，包含采集、训练、候选验证、冻结和五集评测。其余五种方法直接评测。请把 Qwen3-8B 的 Vanilla、CGRS 和 ETCRC 在 MATH500、AMC23 上的三轮测试留在指定的同一张卡上。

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

**前置条件**为本模型冻结的全维 Hidden K3 控制器，以及 MATH500 上三轮完整的 E1 Vanilla 分片和评分。两者齐备后即可启动，不需要等其他基线，也无需另备训练题池。

每个模型按[固定题序](configs/paper/panels/e5_pool.csv)取至多 100 道合格题。每题用预设种子选一个三轮前缀和候选词均相同的触发位置。选点不看分数或正误。原解答及评分即 A。S 在候选词提交前用冻结控制器打分，强制抑制一次，后续全部允许。两支都受同一个 16,384 总预算和第 9,830 步思考边界约束，前缀不重复计费。

```bash
python3.11 paper.py e5 --model qwen3-8b --gpu 0

python3.11 paper.py e5 --model deepseek-r1-distill-llama-8b --gpu 0
```

选点时，若 E1 已计算替代词，三轮必须有同一合法替代词，S 首词也必须与之相同。Qwen3-8B 的计时 Vanilla 不额外计算替代词，改由三轮 S 相互核对。每次重放都用已保存的 Hidden 和冻结控制器复算分数，绝对误差上限为 `1e-5`。同一前缀三轮的 S 首词和分箱必须一致，分数相对首轮的绝对差不超过 `1e-4`。分箱使用首轮 `p_S`，逐轮实值另存为 `replay_p_S`。检查在作答写入前和汇总时各执行一次。遇到漂移可用原命令加 `--batch-size 1` 重试，保留已通过的作答和原选点。

运行 `paper.py report` 后，`reports/E5/pairs.jsonl` 保存逐轮配对。`summary.json` 按 [0, .25]、(.25, .50]、(.50, .75]、(.75, 1] 统计不同前缀数、仅 A 正确与仅 S 正确的比例、双正确配对数，以及双正确时 A 减 S 的平均续写 token 数。比例字段在 0 到 1 之间，制表时转为百分数。空分箱没有估计值。

<a name="paper-e6"></a>

### E6　推理效率（复用 E1）

E1 的 Qwen3-8B 主配置自动记录 Vanilla、CGRS 和 ETCRC 的单请求时间。覆盖 MATH500 全部 500 题与 AMC23 全部 40 题，合计 `540 × 3 种方法 × 3 轮 = 4,860` 条已有作答。预热使用合成问题，每题前清空前缀缓存，计时包括策略、主回答和全部辅助调用，不计加载、预热、磁盘写入或判分。计时和汇总都会核验每题首个主请求的 `num_cached_tokens` 为整数 0。缺失或命中缓存的首请求无法通过。同一道题内的后续辅助调用可以复用缓存。

`paper.py report` 会生成 E6 结果。也可在协调机单独执行下列检查，缺少可比记录时返回失败。绘图需要 Matplotlib 3.8 或更新版本，可在独立绘图环境运行。

```bash
python3.11 paper.py e6
python3.11 scripts/plot_inference_efficiency.py --report "results/paper-v0.2/$ETCRC_CAMPAIGN/reports/E6" --output etcrc-efficiency.pdf
```

`means.json` 记录每个数据集上三种方法的平均秒数。`paired_speedups.jsonl` 对 MATH500 每题先求各方法三轮平均值，再用 Vanilla 除以对应方法，横轴为总生成 token 加速比，纵轴为实际耗时加速比。两个轴均大于 1 时表示生成更短且更快。散点低于虚线表示实际时间收益小于 token 数所预示的收益。仅排版时，可用 `--placeholder` 代替 `--report 路径` 生成空图。

### 汇总结果

将各站点的分片归集到同一 campaign 后，在协调主机执行以下命令。第一条查看进度，第二条核对分片并重建 E1–E6 报告。

```bash
python3.11 paper.py status
python3.11 paper.py report
```

E1–E4 的 `datasets.jsonl` 和 `macro.jsonl` 直接提供论文的 `compression_rate_pct`。逐集 CR 为 100 × 方法平均生成量 / 同骨干 Vanilla 平均生成量，宏平均对五个数据集的 CR 取等权平均。原有 `vanilla_tokens_saved_pct` 表示节省百分比。例如从 10,000 缩短到 6,000 时，CR 为 60%，节省 40%。缺少完整 Vanilla 对照时两项都为 `null`。

### 已经在旧版运行的任务

本版默认 campaign 为 `paper02_deer`。升级前请检查各机器上的 `ETCRC_CAMPAIGN`，改用同一个新名称。原始权重和冻结题单可继续使用。旧版 `0762376` 的训练标签使用严格判分，须在新 campaign 重新采集、拟合、选轮和评测。保留旧归档与版本锁，旧任务可在原提交继续运行。历史批量作答缺少同卡单请求的计时凭据，不能用于新版 E6。旧版 E5 题池和生成预算不同，也不能并入本版。请使用新目录并保留原始产物。

旧版 `4d59102` 的基线可以在原检出、原 campaign 中用 `--repeat 1`、`--repeat 2`、`--repeat 3` 分别补齐缺轮。旧版执行 `python3.11 paper.py report` 后，在新版检出中运行下方命令，无需第四轮。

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

多站点静态分工也可以一条命令生成。`serial_latency=true` 的 198 个分片统一分配到按名称排序的首个站点，该站点需把这些分片排在同一张卡上顺序执行。清单只列出命令、分片和租约，不会提交任务。

```bash
python3.11 scripts/paper_assign.py --campaign "$ETCRC_CAMPAIGN" --sites site_a,site_b --stage test --output /tmp/etcrc-assign
```

五集规模依次为 MATH500 500、AMC23 40、AIME24 30、AIME25 30、GPQA_D 198。验收目标是 84 个唯一配置，正式五集共 201,096 个作答，另有 18,900 个验证作答。E2–E4 的引用和 E6 汇总不增加作答数。E5 最多另生成 600 条续写。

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
