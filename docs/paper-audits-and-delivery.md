# E5、E6 与外机交接

在已按仓库说明完成安装的实验机上，从仓库根目录执行以下命令。各机器使用同一份代码、配置、锁定数据和 campaign 名。完整归档含题面或可还原题面的 Token，请只通过获授权的研究存储传递。

在当前终端使用[启动 E1 时的 campaign](../README.md#paper-shell)。若 E1 使用自定义名称或工作目录，请沿用相同的 `ETCRC_CAMPAIGN` 和 `ETCRC_WORKSPACE`。先用 `status` 核对路径。

```bash
export ETCRC_CAMPAIGN=paper02_etcrc_dynamic_v1
python3.11 paper.py status
```

## E5 同一前缀下的一次干预

先在每个模型上完成主控制器的选择与冻结，并汇齐三轮 E1 Vanilla MATH500 分片（每轮 20 片）。E5 只需要这个模型的主控制器和 Vanilla 数据。可以在其他基线仍在运行时启动。

```bash
python3.11 paper.py e5 --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}" --model deepseek-r1-distill-qwen-7b --gpu 0
python3.11 paper.py e5 --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}" --model deepseek-r1-distill-llama-8b --gpu 0
```

1. 读取完整封存的三轮 E1 Vanilla MATH500 轨迹。按每轮实际思考内容长度 `n = thinking_content_tokens` 划分三段，不计结束标记和回答。第 `i` 个思考 Token 从零开始编号，`floor(3*i/n)` 为 0、1、2 时分别属于早、中、晚段。只使用具有已记录合法替代词的 SR18 触发位置。
2. 按 [MATH500 固定题序](../configs/paper/panels/e5_pool.csv)检查全部 500 题。每题枚举三轮对应三段的六种排列，保留每轮都能在指定段内选点的排列。用固定种子 `2026121115` 与模型名、题号计算稳定摘要，取摘要最小的可行排列，再按轮次、阶段和位置取摘要最小的触发词。每题三轮各用一次，早、中、晚各出现一次。无可行排列则整题排除，保留各轮可用阶段，不跨段或跨轮补位。
3. A 直接复用该轮 Vanilla 的作答和判分。S 以同一提示与候选词前的原始 Token 为前缀，重新预填获取 Hidden 和 logits。使用历史候选词的词族和该候选词与历史替代词的当前 logit 差，保留有符号差值，按训练时的特征变换将负差截为零。CPU 复核控制器分数，误差上限为 `1e-5`。首个 Token 固定为 E1 同轮记录的替代词，随后全部允许。已生成前缀占用原预算。两支均按完整作答评分，长度从干预位置算起。
4. 每对按自身的 `p_S` 分箱。记录重算时未屏蔽与屏蔽 SR18 后的最高分 Token，并分别统计其与历史候选词、替代词不一致的次数。此类排名变化不改变选点或干预词。历史来源不全、错轮、前缀不一致、干预词不符或控制器复算失败仍会阻止封存。

`E5_score/<model>/panel/selected.json` 记录逐轮选点及排除原因，`single_S/rNN/shards/sNNNN/` 保存分片。报告在 `reports/E5/` 中给出总体和分阶段的结果。各模型实际合格题数取决于各自的 E1 轨迹。

## E6 独立测量单请求延迟

完成 DeepSeek-R1-Distill-Qwen-7B 的 E1 全维 Hidden K3 控制器选轮后，单独安排一张空闲 GPU。[固定题单](../configs/paper/panels/e6_timing.csv) 按 E1 冻结题序使用全部 30 道 AIME24 和全部 40 道 AMC23。Vanilla、ETCRC 各跑三轮，共 420 条计时作答。三轮沿用同一份冻结控制器和 E1 的三组引擎种子，每轮分别为两种方法预热。主实验的同名配置可正常并发。

```bash
# 生成或续跑，自动核验。需要同一台主机和同一张独占卡
python3.11 paper.py e6 --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}" --gpu 4

# 已生成或已导入完整记录时，可在 CPU 端重建 E6 报告
python3.11 paper.py e6 --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}"
python3.11 scripts/plot_inference_efficiency.py --report "${ETCRC_WORKSPACE:-.}/results/paper-v0.2/${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}/reports/E6/standalone" --output etcrc-efficiency.pdf
```

- 启动前确认没有外部 GPU 计算进程。预加载 ETCRC 的冻结控制器，两种方法分别使用合成题预热。恢复时只对仍需生成的方法重新预热。每题开始前请求清空前缀缓存，首个主请求必须实际命中 0 个缓存 token。后续同题调用可复用前缀。
- 计时包含模型生成、策略和辅助调用。加载、预热、判分、写盘以及题目前后的 GPU 进程检查均在单题时钟之外。每个方法同一时刻只运行一题，延迟与 token 比值都以同题 Vanilla 为分子。
- `paper.py report` 汇总 E1–E5 和离线成本。`paper.py e6` 单独核验 E6，读取 `E6_timing/deepseek-r1-distill-qwen-7b/` 和冻结控制器证据，保留原 E1 中的旧计时。绘图脚本从逐题记录重算数值，使用 Matplotlib。排版样图须显式指定 `--placeholder`。

## 分片交付

```bash
python3.11 paper.py export --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}" --bundle /private/outgoing/site-a-0001 \
  --include E1_main/qwen3-8b/Qwen3-8B__Vanilla/test/MATH500/r01/shards/s0000
python3.11 paper.py import --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}" --bundle /private/incoming/site-a-0001
python3.11 paper.py report --campaign "${ETCRC_CAMPAIGN:?请先设置 ETCRC_CAMPAIGN}"
```

包是普通目录，可通过私有共享存储或离线卷整体搬运。`--include` 是 campaign 目录内的相对路径，可重复指定；出站目录位于 campaign 之外。选择一个已封存单元时会递归补齐其声明的依赖。例如指定控制器的 `fit/selected.json`，会附带三候选、预处理器、训练日志和选轮引用的验证片及其封存账本。打包时按控制器在冻结矩阵中的路径查找物理采树归档，核对模型、revision、训练深度和视图摘要。包内包含训练清单、按冻结顺序排列的所有题目回执、深度视图及其引用的原始轨迹和 Hidden；PCA 两臂还包含相同深度的 `transforms/kN/pca32.npz` 和 `identity.json`。仅指定真实 `fit/models.json` 也会补齐采树依赖和拟合材料，单独交付该文件不会附带之后的选轮结果。

这类包可能接近完整物理采树归档的大小。发送端为包副本预留空间，接收端为暂存和隔离冲突预留空间。同一 K4 归档派生的多个控制器可在一次导出中重复使用 `--include`，同路径对象在一个包中只复制一次。将已批准传输的包先交协调站点导入；分批传输的不同包仍各自包含其声明依赖，接收端校验后复用同哈希对象。选轮证据需要与目标 campaign 和 release 一致。E5/E6 或测试分片引用已选权重时，先让接收端拥有相应 `fit/selected.json` 的完整交付，或在同包显式包含它。采集 GPU 小时需要独立的 worker 成本回执，可在工人退出后追加相应 `collection/<model>/kN/workers`，也可在该阶段完成后整体交付物理采树目录。

选择 `E5_score/<model>` 可交付选点清单和 S 续写，并自动带上引用的 E1 Vanilla 分片、评分、主机和验收记录。接收端需持有匹配的冻结控制器，或在同一包中带上对应的 `fit/selected.json`。E6 使用 `--include E6_timing/deepseek-r1-distill-qwen-7b` 单独交付，附带固定设备记录、引擎与基线验收凭据。生成完成并退出后再导出，在接收端导入匹配的主控制器与 E6 包后运行 `paper.py e6`。

`bundle.json` 记录对象位置、大小、SHA256、依赖、已封单元、预期题键、错误文件和来源 attempt。`SHA256SUMS` 对应包内全部对象及清单。接收方拒绝链接、越界路径、错误版本或缺件，先复制至私有暂存区二次检验，再持锁发布。普通失败会撤销本次新增文件；进程硬中断会在下次导入或出报表时按日志恢复。已有相同内容幂等跳过。出现已封存内容或科学键冲突时，保留本地原件，并将整份新交付移入 `conflicts/<bundle hash>/`，返回 `status=conflict`。由协调端按站点分工或租约核实归属，切勿按得分裁决。归集和生成报告在单一协调端完成。

## 断点与跨机归属

- 自然采树的 `manifest.json` 固定原 campaign 和 release。各条物理轨迹在 `outcome.json` 中指向产生它的主机、引擎实例、并发数和预填充回执哈希。一次中断前后可以有不同的产生者；恢复时保留每条已完成轨迹的原始记录。题目回执汇总产生者，训练绑定每题汇总的哈希。验证、测试和报表复查这些小回执与引擎凭据，不逐分片重读全部物理轨迹。
- 每份现场基线方法验收存于 `release/fidelity/<model>/<method>/<host_digest>/`。同一主机配置在该 campaign 内只做一次 CPU 样例验收。两个站点共同完成的分片会带上实际产生作答的各站点凭据。仓库里的同名参考样例用于逐项比对，不能代替站点的现场记录。
- 分片判分缓存绑定原作答、参考答案和判分版本。作答完整时只重判缺失或不匹配的评分。E5 从 E1 读取 A，续跑只补尚未完成的 S。
- E6 要求两种方法、两个数据集、三轮的全部 420 条计时作答齐全，各轮种子必须与 E1 对应。计时主机或物理 GPU 不同、时间区间重叠、同一键重复或凭据缺失均会阻止发布。核对 `reports/E6/standalone/summary.json` 中的 `missing`，在相同版本和指定设备上补齐源任务后重新汇总。

## 报告

`reports/E1/` 至 `E4/` 各有 `rounds.jsonl`、`datasets.jsonl`、`macro.jsonl`、`controllers.jsonl`、`missing.jsonl` 和 `refs.jsonl`。逐集准确率以百分数表示，宏平均对五个数据集等权。E4 的 `collection_cost.json` 记录物理采树与各深度视图的开销。

- `reports/E5/` 包括 `pairs.jsonl`、`summary.json`、`refs.jsonl` 和每个有完整配对的模型的 SVG。分箱左端仅在首箱闭合，右端均闭合。A only 和 S only 的分母为箱内全部配对，Both 为双正确配对数，Saved 仅在双正确配对上取平均。分箱无观测时比例或均值为 `null`。
- `reports/E6/standalone/` 中，`requests.jsonl` 含单题逐轮耗时和种子，`means.json` 含四组均值，先按题平均三轮，再按数据集平均各题。`paired_speedups.jsonl` 含 AIME24 上的 30 个配对点，分别按同题 Vanilla 和 ETCRC 的三轮平均 token 数、平均耗时计算比值。`summary.json` 和 `refs.jsonl` 记录完整性与来源。`reports/E6/offline_cost.json` 另列七个骨干的一次性训练与选轮成本，不计入在线延迟。验证分片的原始耗时分别保留。汇总 GPU 小时时，同一次连续调度内重叠的时间区间只计一次，旧版串行记录仍按原值累计。
