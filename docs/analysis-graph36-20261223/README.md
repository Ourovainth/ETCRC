# Graph36 逐题分析数据

对应本分支的 [E1 主实验](../e1-graph36-20261223/) 和 [E2 动作消融](../e2-graph36-20261223/)。使用当次封存的题单、判分和控制器，包含 GPQA-D 选项修订版。每项评测有 **三轮**。两组实验分别保留各自的版本锁，详见 [E1 来源](../e1-graph36-20261223/provenance.json) 和 [E2 来源](../e2-graph36-20261223/provenance.json)。

| 目录 | E1 作答 | 验证作答 | 选中 epoch | 训练题 | 根 | 决策节点 | K3 叶路径 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [qwen3-32b](qwen3-32b/) | 14,364 | 900 | 160 | 500 | 1,460 | 8,732 | 10,374 |
| [qwq-32b](qwq-32b/) | 14,364 | 900 | 40 | 500 | 1,462 | 8,968 | 10,586 |
| [qwen3-14b](qwen3-14b/) | 14,364 | 900 | 600 | 500 | 1,466 | 8,768 | 10,448 |

## 从哪里开始

- 看错误和长度变化，先读 `e1.csv.gz`。每个模型有 798 题 × 6 种方法 × 3 轮。固定模型、题号和轮次，比较 ETCRC 与各基线。结果表按五个数据集等权汇总，直接平均全部作答会提高 MATH500 的权重。
- 看选轮依据，读 `selection.csv` 和 `validation.csv.gz`。每个候选在同一批 100 道 MATH 验证题上跑三轮，按 `20480 × 正确数 − 总 Token` 最大选轮，同分取较早的 epoch。题号沿用 MATH 原始划分，项目中的训练与验证划分以所在表为准。请用验证集调整方法，保留 E1 作最终评估。
- 研究抑制动作，先将 `paired_actions.csv.gz` 的 `h=1` 行与 `nodes.csv.gz` 连接。可以按触发类型或训练节点分数分组，比较正确率差和节省的 Token。这些数据来自训练树。独立的 E5 需要在评测前缀上另做配对。
- 如需拟合使用全维 Hidden 的控制器，请通过获授权的研究存储取得对应模型的 `hidden.npy`。公开表含廉价特征、树结构和收益。题面、参考答案、完整作答、可还原文本的 Token 序列及原始 Hidden 均留在受限包中。

在本目录运行以下示例，用标准库核验文件和统计，或用 pandas 分析单步抑制。

```bash
python3 verify.py
```

```python
import pandas as pd

model = "qwen3-32b"
nodes = pd.read_csv(f"{model}/nodes.csv.gz")
pairs = pd.read_csv(f"{model}/paired_actions.csv.gz")
one = pairs.query("h == 1").merge(
    nodes, on=["model", "question_id", "node_id"], validate="one_to_one"
)
print(one.groupby("trigger_family").agg(
    nodes=("node_id", "size"),
    accuracy_change=("delta_correct_S_A", "mean"),
    tokens_saved=("saved_tokens_A_S", "mean"),
))
```

## 逐题与决策表

每个模型目录结构相同。CSV 均为 UTF-8，`.gz` 可直接由 pandas 读取。作答键为 `model, method, epoch, dataset, question_id, repeat`。基线的 epoch 为空。跨方法配对时去掉 method 和 epoch。即使题号和轮次相同，不同配置也可能生成不同前缀。

| 文件 | 内容 |
|---|---|
| `e1.csv.gz` | 六种方法的正误、生成长度、结束原因、强制收尾、人工复核标志和动作计数 |
| `e2_new.csv.gz` | 每模型 4,788 条新增作答，含 AlwaysSuppress 与 RandomSuppress-0.5。与 E1 中 Vanilla 和 ETCRC 两组拼接得到完整 E2 |
| `validation.csv.gz`、`selection.csv` | 三个候选的逐题作答、选轮总分、选中标志及权重摘要 |
| `e1_etcrc_events.csv.gz`、`validation_etcrc_events.csv.gz` | ETCRC 逐次决策。用作答键关联，另以从 0 开始的 decision_index 排序。无触发时只有作答行 |

`total_tokens = main_tokens + probe_tokens + estimate_tokens`，统计生成开销。`dataset_index` 从 0 开始，`repeat` 从 1 开始。`legal_events` 只计 SR18 事件，其他机制的基线在该列记 0。A 表示放行，S 表示抑制。ETCRC 在 `p_S > 0.5` 时请求 S，requested 与 actual 分别记录请求和执行，fallback 标记回退。没有此类事件时分数均值和最大值留空。分数是控制器的动作概率，不能直接解释为正确率增益。

## K3 反事实训练树

节点用 `model, question_id, node_id` 连接，根用 `model, question_id, root_id` 连接。同一节点可能出现在多条路径中。

| 文件 | 内容 |
|---|---|
| `train_questions.csv`、`roots.csv` | 题目索引、难度和计数，各根对应的节点、位置分段与前缀长度 |
| `nodes.csv.gz` | 每节点 15 个解码特征、4 个触发类型指示量和 3 个候选的训练集分数。train_p_S_e* 由保存的控制器在 CPU 上重算。hidden_row 是本模型 Hidden 矩阵从 0 开始的行号 |
| `edges.csv.gz` | 各节点 A、S 两条边，含实际动作、本段 Token、后继及终止信息。next_is_decision 为 1 时可在节点表继续查找 |
| `paired_actions.csv.gz` | 每个节点和可用剩余深度 h 各一行。先选 A 或 S，余下 h−1 步按效用最优，之后自然续写。h=1 只干预当前动作。tokens 是从该节点起算的剩余长度 |
| `leaves.csv.gz` | 训练使用的根到叶路径，含动作串、依次经过的节点、最终正误、根后长度、总长度和效用。提前结束时尾部节点留空 |
| `loss.csv` | 600 个 epoch 各自更新前的训练损失，权重文件保存的是更新后状态 |

效用为 `correct − remaining_tokens / 20480`。配对表的正确性差和效用差取 S 减 A，节省量取 A 的长度减 S 的长度，正值均表示 S 更好。效用打平时 best_action 为 A。

训练时按路径上每步实际动作的概率相乘得到路径概率，按此加权求每个根的期望效用，再在题内平均各根，最后在有效训练题间平均并取负。best_action 供分析使用，训练目标为路径期望效用。控制器不接收 h，部署时不限决策次数。
