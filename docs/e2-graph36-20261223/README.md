# E2 动作消融 · 三个模型的三轮结果

2026 年 12 月 23 日汇总。E2 比较四种策略在反思触发点的选择。Vanilla 始终放行，AlwaysSuppress 始终请求抑制，RandomSuppress-0.5 在每个触发点以 50% 概率请求抑制，ETCRC 在控制器预测的抑制概率大于 0.5 时请求抑制。

## 五集宏平均

每格为 **准确率（%） / 每题总生成 Token**。粗体分别标出同一模型下的最高准确率和最低 Token。表内数值四舍五入，CSV 保留六位小数。

| 策略 | Qwen3-32B | QwQ-32B | Qwen3-14B |
|---|---:|---:|---:|
| Vanilla | 77.22 / 8,092 | 70.98 / 7,245 | **78.42** / 8,080 |
| AlwaysSuppress | 76.22 / **7,196** | **71.97** / **5,680** | 75.01 / **7,181** |
| RandomSuppress-0.5 | 76.47 / 7,605 | 71.33 / 6,438 | 75.69 / 7,722 |
| ETCRC | **78.19** / 7,340 | 70.55 / 6,335 | 77.36 / 7,370 |

## 状态选择与随机抑制

下表列出 ETCRC 减去 RandomSuppress-0.5 的差值。准确率差为正表示 ETCRC 答对率更高，Token 差为负表示其生成更短。

| 模型 | 准确率差（百分点） | 每题 Token 差 | ETCRC 实际抑制率 | 随机策略实际抑制率 |
|---|---:|---:|---:|---:|
| Qwen3-32B | +1.72 | -265 | 48.52% | 50.08% |
| QwQ-32B | -0.78 | -102 | 23.77% | 50.19% |
| Qwen3-14B | +1.67 | -352 | 14.79% | 50.07% |

Qwen3-32B 和 Qwen3-14B 上，ETCRC 比随机策略更准确，平均作答也更短。Qwen3-14B 上准确率最高的是 Vanilla。QwQ-32B 上，始终抑制同时取得最高准确率和最低 Token。

策略会改变后续轨迹及触发次数。Qwen3-32B 上，ETCRC 和随机策略的实际抑制率接近。另两个模型上，ETCRC 的抑制率明显更低。这组对比同时受到抑制时机和频率的影响，不能单独量化固定抑制频率下的时机收益。

## 统计与来源

每个模型、每种方法在 MATH500（500 题）、AMC23（40 题）、AIME24（30 题）、AIME25（30 题）和修订选项后的 GPQA-D（198 题）各运行三轮。每个组合共 2,394 条作答。总计 **28,728 条作答**，其中 14,364 条来自 [E1](../e1-graph36-20261223/README.md) 的 Vanilla 和 ETCRC，另 14,364 条为 E2 新增的两种抑制策略。各表的 `generation_owner` 标记作答来源。

| 文件 | 内容 |
|---|---|
| [macro.csv](macro.csv) | 12 行五集宏平均，含相对 Vanilla 的准确率变化和 Token 节省率 |
| [datasets.csv](datasets.csv) | 60 行逐集三轮均值，含答对数、Token 分项和动作计数 |
| [rounds.csv](rounds.csv) | 180 行逐轮结果，含引擎种子、作答数和复核数 |
| [provenance.json](provenance.json) | 基础提交、题单、模型与控制器版本、源码摘要和两组运行的版本锁 |

- 逐轮准确率为 `100 × correct / answers`。每题总生成 Token 为 `(main_tokens + probe_tokens + estimate_tokens) / answers`。先对同一数据集的三轮取均值，再对五个数据集等权平均。
- `vanilla_accuracy_delta_pp` 为同模型下相对 Vanilla 的准确率差（百分点）。`vanilla_tokens_saved_pct` 先逐集计算 `100 × (1 − 方法每题 Token / Vanilla 每题 Token)`，再取五集等权平均。
- `legal_events` 为合法触发次数，`requested_S` 和 `actual_S` 分别为请求和实际执行抑制的次数。`suppression_rate_pct` 以汇总后的事件计数计算，即 `100 × actual_S / legal_events`。各事件按次计权。
- 两个 32B 模型使用 `paper02_graph36`，14B 使用 `paper02_graph36_14b`。实验基于 [b7cb815](https://github.com/Ourovainth/ETCRC/commit/b7cb815bd98c0757bd7f59c41c6f241783114b5c) 和本地 Graph36 改动，沿用 B16384、思考比例 0.6、最多 36 题并发、跨分片连续补题及解码 CUDA Graph。32B 续跑时使用共享 GPU，KV 缓存调整为 160 GiB。断点续跑可能改变组批和个别输出。
- 两组运行分别通过原版本的 `paper.py report` 核验。发布前核对了 1,224 个封存分片的评分摘要、题号集合和计数，并复算表中指标。两条复核记录均来自 E1 的 Vanilla。这里只发布汇总统计和版本信息，不含原始作答、题面、模型权重或本地运行补丁。
