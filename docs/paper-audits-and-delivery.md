# E5、E6 与外机交接

在已按仓库说明完成安装的实验机上，从仓库根目录执行以下命令。各机器使用同一份代码、配置、锁定数据和 campaign 名。以下用 `trial01` 举例。完整归档含题面或可还原题面的 Token，请只通过获授权的研究存储传递。

## E5 单次干预

```bash
python paper.py e5 --campaign trial01 --model qwen3-8b --gpu 0
python paper.py e5 --campaign trial01 --model deepseek-r1-distill-llama-8b --gpu 0
```

需先完成该模型主 K3 控制器的训练、选轮，准备七份锁定的原 MATH train parquet。自定义来源目录可用 `--parquet-dir` 指定。每个模型从同一预排序池依序纳入最先有合法事件的 100 题。每个检查点保留题号、源位置、已提交 ID、候选、替代 ID、分数、观察量和固定前缀；各臂预算包含其提交的第一个动作。双臂在每轮独立回放原候选。批量回放若发生漂移，以同一输入单请求复查；复查仍不一致会留下失败回执并停止，不另抽替代点。自然思考没有强制闭合子预算。

`panel/selected.json` 封存按顺序扫描的候选文件哈希。`paired/rNN/<checkpoint>/{A,S}/` 分别保存原始结果和线上判分。`G_main` 是含公共前缀的完整回答长度；`source_new_tokens` 统计该臂真实采样的回放及后续生成步数。重复运行使用完整配对的封存哈希，只有仍需生成时才创建引擎。选点不足会保留实际分母。完整但需要重新判分的记录应使用独立的判分版本、保留原始封存文件。

## E6 区块计时

```bash
python paper.py e6 --campaign trial01 --model qwen3-8b --gpu 0
python paper.py e6 --campaign trial01 --model qwen3-32b --gpu 0
```

每模型 48 块。只复现其中一个区块可用 `--method vanilla --repeat 1 --load 8`。正式跨方法比较使用相同硬件和约定的轮转方法次序。每块独立启动引擎，执行同方法的固定面板外预热题，排空并重置前缀缓存，再执行轮转的 50 题。显存来自分配设备的 nvidia-smi 采样，包括进程外占用，因而还需由运行方说明设备是否独占。毫秒级尖峰可能漏采。GPU 占用、初始化、暖机时间与主墙钟分列；CPU 判分不计入墙钟。中断会保留已完成题和错误，恢复时对整个区块重新计时。已完成的区块只核实内容哈希。

## 分片交付

```bash
python paper.py export --campaign trial01 --bundle /private/outgoing/site-a-0001 \
  --include E1_main/qwen3-8b/Qwen3-8B__Vanilla/test/MATH500/r01/shards/s0000
python paper.py import --campaign trial01 --bundle /private/incoming/site-a-0001
python paper.py report --campaign trial01
```

包是普通目录，可通过私有共享存储或离线卷整体搬运。`--include` 是 campaign 目录内的相对路径，可重复指定；出站目录位于 campaign 之外。选择一个已封存单元时会递归补齐其声明的依赖。例如导出控制器的 `fit/selected.json` 会附带三候选、预处理器、训练日志、选轮引用的验证片及其六份账本。发送依赖某个权重的测试或验证记录前，应先让接收方拥有相应权重及其拟合材料，也可同包显式包含该 `fit/models.json`。要恢复采集树本身，另交付对应 `collection/<model>/kN/` 含视图、事件大对象和 worker 成本回执。选择 `E5_score/<model>/` 可交付全部双臂、候选和观测对象。完整 E6 区块可选择其 `cNN/rNN/`。

`bundle.json` 记录对象位置、大小、SHA256、依赖、已封单元、预期题键、错误文件和来源 attempt。`SHA256SUMS` 对应包内全部对象及清单。接收方拒绝链接、越界路径、错误版本或缺件，先复制至私有暂存区二次检验，再持锁发布。普通失败会撤销本次新增文件；进程硬中断会在下次导入或出报表时按日志恢复。已有相同内容幂等跳过。出现已封存内容或科学键冲突时，保留本地原件，并将整份新交付移入 `conflicts/<bundle hash>/`，返回 `status=conflict`。由协调端按站点分工或租约核实归属，切勿按得分裁决。归集和生成报告在单一协调端完成。

## 报告

`reports/E1/` 至 `E4/` 各有 `rounds.jsonl`、`datasets.jsonl`、`macro.jsonl`、`controllers.jsonl`、`missing.jsonl` 和 `refs.jsonl`。正式值只覆盖齐套的分母。逐集准确率以百分数表示，宏平均的五集权重相同；Token 节省率也先逐集比较 Vanilla 再等权平均。E2/E3/E4 引用 E1 的原分片。E4 在 `collection_cost.json` 区分物理采集、浅视图和估算成本。E5 保留分箱分母、仅 A/仅 S 正确率和有条件长度差，并生成各模型 SVG。E6 保留区块原值和可比的四轮均值。空报告和缺失清单也可在 CPU 上重建，不据此推断模型性能。
