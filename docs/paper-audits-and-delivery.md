# E5、E6 与外机交接

在已按仓库说明完成安装的实验机上，从仓库根目录执行以下命令。各机器使用同一份代码、配置、锁定数据和 campaign 名。以下用 `trial01` 举例。完整归档含题面或可还原题面的 Token，请只通过获授权的研究存储传递。

## E5 单次干预

```bash
python paper.py e5 --campaign trial01 --model qwen3-8b --gpu 0
python paper.py e5 --campaign trial01 --model deepseek-r1-distill-llama-8b --gpu 0
```

需先完成该模型主 K3 控制器的训练、选轮，准备七份锁定的原 MATH train parquet。自定义来源目录可用 `--parquet-dir` 指定。每个模型从同一预排序池依序纳入最先有合法事件的 100 题。每个检查点保留题号、源位置、已提交 ID、候选、替代 ID、分数、观察量和固定前缀；各臂预算包含其提交的第一个动作。双臂在每轮独立回放原候选。批量回放若发生漂移，以同一输入单请求复查；复查仍不一致会留下失败回执并停止，不另抽替代点。自然思考没有强制闭合子预算。

`panel/selected.json` 封存按顺序扫描的候选文件哈希。`paired/rNN/<checkpoint>/{A,S}/` 分别保存原始结果和线上判分。`G_main` 是含公共前缀的完整回答长度；`source_new_tokens` 统计该臂真实采样的回放及后续生成步数。重复运行使用完整配对的封存哈希，只有仍需生成时才创建引擎。汇总时读取本轮冻结题池、自然生成轨迹及工作机回执，复核合法事件、控制器得分和每个配对。选点不足 100 只有在 500 个候选全部核对后才保留实际分母。零事件单独标记为不可估计。完整但需要重新判分的记录应使用独立的判分版本、保留原始封存文件。

## E6 区块计时

```bash
python paper.py e6 --campaign trial01 --model qwen3-8b --gpu 0
python paper.py e6 --campaign trial01 --model qwen3-32b --gpu 0
```

每模型 36 块。只复现其中一个区块可用 `--method vanilla --repeat 1 --load 8`。正式跨方法比较使用相同硬件和约定的轮转方法次序。每块独立启动引擎，执行同方法的固定面板外预热题，排空并重置前缀缓存，再执行轮转的 50 题。ETCRC 在预热前于工作进程加载冻结头并执行一次读出，作者方法在预热时装入执行代码。每 0.2 秒加查询耗时采样设备显存和计算进程 PID，核对它们是否属于本任务进程树。未能确认独占或未达到目标并发的区块保留原值，排除出三轮速度均值。采样间隔内的短时作业及显存尖峰可能漏采。Vanilla 的端到端墙钟包含事件记录和替代 Token 查找开销。GPU 占用、初始化、暖机时间与主墙钟分列；CPU 判分不计入墙钟。中断会保留已完成题和错误，恢复时对整个区块重新计时。已完成的区块只核实内容哈希。

## 分片交付

```bash
python paper.py export --campaign trial01 --bundle /private/outgoing/site-a-0001 \
  --include E1_main/qwen3-8b/Qwen3-8B__Vanilla/test/MATH500/r01/shards/s0000
python paper.py import --campaign trial01 --bundle /private/incoming/site-a-0001
python paper.py report --campaign trial01
```

包是普通目录，可通过私有共享存储或离线卷整体搬运。`--include` 是 campaign 目录内的相对路径，可重复指定；出站目录位于 campaign 之外。选择一个已封存单元时会递归补齐其声明的依赖。例如指定控制器的 `fit/selected.json`，会附带三候选、预处理器、训练日志和选轮引用的验证片及其封存账本。打包时按控制器在冻结矩阵中的路径查找物理采树归档，核对模型、revision、训练深度和视图摘要。包内包含训练清单、按冻结顺序排列的所有题目回执、深度视图及其引用的原始轨迹和 Hidden；PCA 两臂还包含相同深度的 `transforms/kN/pca32.npz` 和 `identity.json`。仅指定真实 `fit/models.json` 也会补齐采树依赖和拟合材料，单独交付该文件不会附带之后的选轮结果。

这类包可能接近完整物理采树归档的大小。发送端为包副本预留空间，接收端为暂存和隔离冲突预留空间。同一 K4 归档派生的多个控制器可在一次导出中重复使用 `--include`，同路径对象在一个包中只复制一次。将已批准传输的包先交协调站点导入；分批传输的不同包仍各自包含其声明依赖，接收端校验后复用同哈希对象。选轮证据需要与目标 campaign 和 release 一致。E5/E6 或测试分片引用已选权重时，先让接收端拥有相应 `fit/selected.json` 的完整交付，或在同包显式包含它。采集 GPU 小时需要独立的 worker 成本回执，可在工人退出后追加相应 `collection/<model>/kN/workers`，也可在该阶段完成后整体交付物理采树目录。

选择 `E5_score/<model>/` 可交付全部双臂、候选和观测对象。完整 E6 区块可选择其 `cNN/rNN/`。

`bundle.json` 记录对象位置、大小、SHA256、依赖、已封单元、预期题键、错误文件和来源 attempt。`SHA256SUMS` 对应包内全部对象及清单。接收方拒绝链接、越界路径、错误版本或缺件，先复制至私有暂存区二次检验，再持锁发布。普通失败会撤销本次新增文件；进程硬中断会在下次导入或出报表时按日志恢复。已有相同内容幂等跳过。出现已封存内容或科学键冲突时，保留本地原件，并将整份新交付移入 `conflicts/<bundle hash>/`，返回 `status=conflict`。由协调端按站点分工或租约核实归属，切勿按得分裁决。归集和生成报告在单一协调端完成。

## 断点与跨机归属

- 自然采树的 `manifest.json` 固定原 campaign 和 release。各条物理轨迹在 `outcome.json` 中指向产生它的主机、引擎实例、并发数和预填充回执哈希。一次中断前后可以有不同的产生者；恢复时保留每条已完成轨迹的原始记录。题目回执汇总产生者，训练绑定每题汇总的哈希。验证、测试和报表复查这些小回执与引擎凭据，不逐分片重读全部物理轨迹。
- 每份现场基线方法验收存于 `release/fidelity/<model>/<method>/<host_digest>/`。同一主机配置在该 campaign 内只做一次 CPU 样例验收。两个站点共同完成的分片会带上实际产生作答的各站点凭据。仓库里的同名参考样例用于逐项比对，不能代替站点的现场记录。
- 分片判分缓存绑定原作答、送判问题和判分版本。只要作答仍完整，评分缺失或不匹配只需重判。E5 也按 A、S 两支分别恢复评分。
- E6 的 `block_comparable` 记录单区块的负载和独占条件，`comparable` 还要求同模型、同负载、同轮的六方法按冻结顺序实测。区块不齐、时间倒序或重叠时，`rotation_exception` 说明原因。显存查询失败只影响受影响区块的可比性。封存后的原始值可回传、可复查，重复启动同一区块不会再生成 50 题。

## 报告

`reports/E1/` 至 `E4/` 各有 `rounds.jsonl`、`datasets.jsonl`、`macro.jsonl`、`controllers.jsonl`、`missing.jsonl` 和 `refs.jsonl`。正式值只覆盖齐套的分母。逐集准确率以百分数表示，宏平均的五集权重相同；Token 节省率也先逐集比较 Vanilla 再等权平均。E2/E3/E4 引用 E1 的原分片。E4 在 `collection_cost.json` 区分物理采集、浅视图和估算成本。E5 保留分箱分母、仅 A/仅 S 正确率和有条件长度差，并生成各模型 SVG。E6 保留区块原值，可比的三轮均值写入 `reports/E6/three_round_means.json`。其 `offline_cost.json` 另列两模型共享采树的物理生成量及 GPU 小时、拟合耗时和选轮验证成本。并行分片运行时间按尝试累加，不能作为端到端历时。空报告和缺失清单也可在 CPU 上重建，不据此推断模型性能。
