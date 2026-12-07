# ETCRC · Qwen3-8B

在能够读取本仓库的 Linux NVIDIA GPU 服务器上，先下载项目和依赖，然后用一条命令运行一种方法。默认使用 GPU 0，每个方法在同一组 798 道题上评测。

## 1. 拉取代码，准备环境

需要 Python 3.11（含 venv）、Git 和支持所选 PyTorch/vLLM CUDA 构建的 NVIDIA 驱动。每个实例在单张卡上加载完整 BF16 模型。确保服务器可以访问 PyPI、Hugging Face 和 GitHub。

```bash
git clone https://github.com/Ourovainth/ETCRC.git
cd ETCRC
bash setup.sh
```

安装脚本按 [requirements](requirements/) 创建采集/训练、vLLM 推理和判分环境，下载 Qwen3-8B、记录实际模型提交号，并从固定上游版本重建题目，校验与原 7B 面板的 SHA-256。运行时用 `--gpu N` 指定卡号；省略时使用运行配置中的默认卡。已有模型或需要调整显存占比时，可填写 `configs/runtime.local.json`，参考 [示例](configs/runtime.example.json)。再次运行安装会复用已有配置。

## 2. 一条命令运行一种方法

| 方法 | 在项目目录执行 |
|---|---|
| **ETCRC：全维 Hidden 线性树策略** | `python3 run.py tree --gpu 0 --background` |
| Vanilla | `python3 run.py vanilla --gpu 1 --background` |
| CGRS | `python3 run.py cgrs --gpu 3 --background` |
| DEER | `python3 run.py deer --gpu 0 --background` |
| NoThinking（Ma） | `python3 run.py nothinking --gpu 0 --background` |
| TALE（TALE-EP） | `python3 run.py tale --gpu 1 --background` |

卡号为示例。用 `--background` 启动后即可在同一终端输入下一条命令，或退出 SSH。各方法使用独立日志和进程锁。省略该参数会在当前终端前台运行。

两种提示基线共用五集题面、vLLM、主解题 B16384 和 DEER 判分。[方法配置](configs/prompt_baselines.json) 保存原始提示与估计上限。

- [NoThinking（Ma 等）](https://arxiv.org/abs/2504.09858) 采用论文正文的完成思考声明，在 assistant 前缀预填思考区并闭合，接一次贪心回答。预填计入输入。
- [TALE-EP](https://github.com/Heart-Meng/TALE/tree/2ffdf22531a292f75a653ecc4c381ef97c56df99) 先由同一模型估计预算，再将软预算指令追加在原题后。适配设置为估算阶段使用 Qwen3 非思考模板、贪心、最多 256 个生成 Token；在估算回复中匹配第一个 `[[数字]]`，未匹配时用 -1，匹配到 `[[0]]` 时用 0；两者均将原值填入提示继续正式解题，并按生成答案判分。旧版 TALE 结果已存在时，须为新版运行选用新的输出目录（runtime 配置的 `output_dir`），防止混合两版结果。正式解题保持 think_ratio=0.6。汇总的总生成量包括估算和解题，另外输出平均估算 Token、未匹配数、零预算数和主解题强制闭合数。各阶段实际输入输出 Token 保存在逐题 requests.json。

### 查看进度与故障恢复

以 tree 为例，默认输出目录下执行：

```bash
cat runs/.jobs/tree/status.json
tail -f runs/.jobs/tree/run.log
```

状态记录当前阶段、尝试次数及异常退出。生成阶段发生可识别的 CUDA OOM 或阶段子进程被 SIGKILL 时，调度器分两次退避重试（60、120 秒）；持续显存不足需释放资源或换卡。科学数据校验失败会停止并保留错误。主机重启或调度器被终止后，重新执行同一条启动命令，已写入结果的题目会跳过，未完成题目会建立新尝试。重启后的旧状态文件可能仍显示 running，以实际进程和日志为准。轻量训练如在保存完整模型清单前中断，将从训练阶段重新开始。

安装阶段也可重复执行 `bash setup.sh`。先确认可用磁盘能容纳两套 GPU 软件、权重、树数据（包括逐事件全词表 Logits）和结果。可先用底层采集脚本的 `--limit 1` 在选定卡上估测实际磁盘与显存。服务器若按管理员策略在退出登录时清理用户全部进程，应通过该服务器的作业系统提交前台命令。

每条命令自动完成五集生成、判分和分数据集汇总。结果在 `runs/<方法名>/summary.json`，包括答题数、待复核数、正确率、平均主生成 Token、含试答的平均总 Token。中断后重新执行原命令，复用已完成的题目。快速检查面板可运行 `python3 run.py tree --check`。

### tree 命令额外完成的工作

1. **采集**。用 Qwen3-8B 在原 500 道 MATH 训练题上生成 Vanilla 主干和 K3 反事实树，记录决策前 Hidden、Cheap 特征及完整路径效用。KV 保留在内存中。
2. **训练**。在训练物理状态上逐维估计均值和标准差。用完整的 4096 维决策前 Hidden 训练一个带偏置的线性层，以 K3 树上完整路径的期望效用为目标。固定种子 2026110401，保存第 40、160、600 轮候选。
3. **选轮**。在独立 100 题上运行 Vanilla 和三个候选，按验证正确率损失与 Token 节省门槛选轮，冻结权重和标准化参数。若均未通过经验门槛，记录回退建议并标记诊断性评测。推理时 Sigmoid 输出严格大于 0.5 执行 Suppress。
4. **测试**。用冻结策略从新提示开始，在线决策次数不限。按题保存轨迹和评分。Vanilla、DEER 和 CGRS 直接进入测试。

## 实验配置

[科学配置](configs/protocol.json) 固定 B16384、think_ratio=0.6 和 Qwen3 原生 thinking 模板。采集、验证和测试均使用该思考比例。Vanilla 和学习策略在已生成 9830 个主 Token 后按同一规则闭合思考。DEER、CGRS 保留各自的试答及转段。评测使用 DEER 对应数据集的判分逻辑，试答成本单列。

| MATH-500 | AIME24 | AIME25 | AMC23 | GPQA-D |
|---:|---:|---:|---:|---:|
| 500 | 30 | 30 | 40 | 198 |

逐题索引和固定来源见 [数据来源](configs/data_sources.json)。安装脚本默认解析一次 Qwen3-8B 的当前快照并保存版本；指定 `ETCRC_REVISION` 可复用已有实验的模型提交。现有目录若含其他模型或协议的结果，程序会在续跑前检查。需要分卡或限制题数时，各阶段的底层脚本保留在 scripts/。

从早期 Hidden + Cheap 协议切换时，请给新运行指定独立的 `output_dir`。当前协议会核验运行清单，旧版控制器权重与新版线性层的格式不同。

### Qwen3-8B 历史 TALE 的 80 题定向补跑

在保存了原始逐题产物和原环境的试验机上使用本分支。沿用原 runtime，令 `output_dir` 指向包含旧 `TALE/` 的父目录。仅有 results 分支汇总表无法恢复题号和估算 Token。已有安装可直接执行：

```bash
git fetch origin
git switch repair/tale-invalid-80
python3 run.py tale-repair --check
python3 run.py tale-repair --gpu 0 --background
```

两条 Python 命令都支持 `--runtime /path/to/runtime.json`。预检读取旧运行的 798 条结果与评分，核对冻结面板、旧成绩和分数据集失败数。仅选取历史终止原因是 `INVALID_BUDGET` 的 80 题（MATH-500 14、AIME24 1、AIME25 1、AMC23 1、GPQA-D 63）。修复时复用原估算请求的完整输出 Token，校验估算提示，重新解析完整回复，再生成正式答案并按既定协议评分。旧估算成本在合并口径中计一次。若原始记录缺失，预检会报错。

补跑结果位于 `<output_dir>/tale-repair-80/TALE/`，冻结补跑清单为同级 `plan.json`（含估算 Token）。`merged_rows.json` 和 `merged_summary.json` 合并原来 718 题与这次 80 题，分别提供逐题来源及五数据集与总体统计。若出现待人工复核项，准确率保持为空。进度见 `<output_dir>/.jobs/tale-repair/status.json` 和 `run.log`。中断后重复启动命令即可。
