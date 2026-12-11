# v0.2 工程验收记录 · 2026-12-11

验收环境为 Linux x86_64、NVIDIA RTX PRO 6000 Blackwell Server Edition、Python 3.11、vLLM 0.10.2、PyTorch 2.8.0、Transformers 4.55.4 和 NumPy 2.2.6。所有 GPU 作答使用独立的合成题或测试权重。本轮没有启动论文正式数据采集、选轮或测试，不把验收目录导入正式 campaign。

| 操作 | 实际观察 |
|---|---|
| 可执行测试 | 47 项 unittest 全部通过。包含自然与强闭边界、并列/空支持、原始全词表与紧凑记录对照、同前缀分支和 K4 浅视图、两种并发度的请求隔离、训练目标、选轮、四轮计费和宏平均、断线及跨机交付冲突 |
| 九模型的基线验收 | [45 份记录](../release/fidelity)，共 229 个 CPU 样例。使用每个模型的冻结 Tokenizer、对应作者方法分支及可控输入，重算了源码和记录的 SHA256 |
| Qwen3-14B 的 [在线测试](verification/paper-v02/online.json) | 两题并发，各执行 Vanilla、Always Suppress、NoThinking、TALE-EP、DEER、CGRS。12 条均自然结束并得到判分，实际生成含辅助调用 5,300 Token。该组在进一步减少在线逐 Token 主机拷贝前运行 |
| Qwen3-14B 的[自然采集测试](verification/paper-v02/natural.json) | 两题各限 128 个新 Token，分别观察 3、2 个思考段触发事件，强制闭合次数均为 0。此限长仅用于硬件冒烟；正式采集预算为 B16384 |
| Distill-Qwen-7B 的[最终在线执行器](verification/paper-v02/online-7b.json) | 两题分别跑 Vanilla、ETCRC 测试控制器、Random、CGRS。两道 Vanilla 将在途数从 2 改为 1 后均有 Token 差异，首次不同的零基偏移为 9 和 86。两题不足以估计一般差异率 |
| 真实 Hidden 干预 | [显式请求出现 Wait 的合成题](verification/paper-v02/event-head.json)上，Distill-Qwen-7B 的已知权重控制器在一个实际 SR18 状态命中并执行 Suppress。两条 DEER 作答均得到 0 分，保留原记录 |
| [采树到控制器闭环](verification/paper-v02/tree-fixture.json) | 真实 vLLM 加载自行构造的 1 层 128 维 BF16 模型，两条合成输入分别有触发、无触发。验收了 5 条物理轨迹、K4 到 K1 的完整尾部、可解析的预提交 Hidden、K3 视图的 3 个根和 10 个逻辑叶、40/160/600 轮候选，以及同一冻结控制器 CPU/GPU 分数 |
| 资源和安装 | 本机使用已有大模型和 GPU 环境。独立评分环境从哈希锁安装并实测，冻结的两个 JSONL 及七个原始 parquet 在 CPU 上核验。未在九套全新 GPU 环境逐一安装全部依赖或跑完正式面板 |

微型模型首次启动时，另一进程释放显存导致 vLLM 的显存估算失败。验收脚本改用固定 256 MiB 临时 KV，避免把共享显存的波动带入这个测试。另一轮排查补齐了测试脚本的 CuBLAS 确定性环境变量。最终闭环通过。完整模型、固定微型模型和 CPU 样例的证据分别保存，不据此报告论文准确率或加速倍数。
