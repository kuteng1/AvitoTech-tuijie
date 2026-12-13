# AvitoTech-tuijie

**Avito ML Cup 2026：在同一条推荐流里，哪些广告应该排在前面？**

这是一个候选重排项目。输入是一次请求（`feed_id`）内的整组广告、用户向量和历史行为；输出是每个候选的排序分数。它不从全库召回，也不把分数解释成联系卖家的概率。

先看一个直接的对照：保留用户、物品、历史和列表交互，给每条广告多加两个数：**它和用户有多像、它和历史中最相近的商品有多像**。在同一验证集的一轮训练记录里，完整 NDCG 从 **0.347364** 到 **0.365298**。再把七维模型改成只训难例，能补回更多原先漏排的正例，但整体 NDCG 反而下降。因此建议先跑 **cos7 全量训练**。

| 单模型 EP6，均为一轮 | NDCG | NDCG@10 | NDCG@30 |
|---|---:|---:|---:|
| raw5：5 个官方标量 | 0.347364 | 0.212709 | 0.283550 |
| cos7：raw5 + 两个余弦 | **0.365298** | **0.236805** | **0.305757** |
| cos7：只用两个难例档 | 0.341176 | 0.204919 | 0.276847 |

完整演进、后续更强模型和最终融合见[从基线到项目最佳的实验史](docs/experiment-history.md)。上表是本公开代码可以复现的 EP6 路线，不是全项目最高分。

这些是**历史离线验证**记录，非线上、非榜单成绩，也不是新跑的结果。打包时重新验证的是 CPU 合成数据流程。详见[实验账本：改了什么、差了多少、哪些不能比较](docs/experiments.md)和[可下载的脱敏训练与验证记录](results/README.md)。

## 先跑通一个小例子

从仓库根目录执行。要求 Python 3.11+，建议使用全新的虚拟环境。下列命令使用 Bash；Windows PowerShell 的激活命令是 `.venv\Scripts\Activate.ps1`。有 GPU 时先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)选择与驱动匹配的包；代码使用包含 `DataLoader(in_order=...)` 的 PyTorch 版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,compare]'
python -m pytest -q
```

没有比赛数据也能跑。以下命令用程序生成 3 个 split，每个 5 组、14 个候选，走一遍真实接口。请在空的 `data/toy` 和 `runs/smoke` 路径下首次运行；重跑时换新的输出目录。

```bash
python -c 'from tests.fixtures import make_competition; make_competition("data/toy")'
python -m avito_5090 inspect --data data/toy --max-feeds 5 --output runs/check.json
python -m avito_5090 train --data data/toy --config configs/smoke_cpu.yaml --output runs/smoke
python -m avito_5090 evaluate --data data/toy --checkpoint runs/smoke/best.pt --device cpu --output runs/smoke/val.json
python -m avito_5090 predict --data data/toy --checkpoint runs/smoke/best.pt --template data/toy/sample_submission.parquet --output runs/smoke/pred.parquet --device cpu
python -m avito_5090 check-submission --predictions runs/smoke/pred.parquet --template data/toy/sample_submission.parquet
```

看到 `val.json` 中 `groups=5`、`rows=14`，且校验命令不报错，说明读取、训练、权重重载、打分和提交文件格式连通。玩具数据仅测试流程，**不用于判断推荐效果**。打包自测使用 Python 3.12、PyTorch CPU、FP32；57 项测试通过，13 项 CUDA 测试与 1 项受限环境的多进程测试跳过。

## 用比赛数据训练

1. 从 [比赛主页](https://ods.ai/competitions/avitotechrecsys2026) 及[官方数据页](https://ods.ai/competitions/avitotechrecsys2026/dataset)按赛事条款获取数据和 `sample_submission.parquet`。本仓库不分发数据、向量或预测结果。
2. 将数据根目录指向**直接包含三个 split 的层级**。模板可单独放置；下面假设它就在根目录。不同 split 的向量索引只在自己的文件内有效。

```text
data/competition/
├── train/
│   ├── impressions/*.parquet
│   └── item_embeddings/{data.meta,data.memmap}
├── val/     # 与 train 目录结构相同
├── test/    # 无 target
└── sample_submission.parquet
```

3. 先检查字段和向量索引，再跑推荐起点 cos7。默认配置使用支持 BF16 的 CUDA 设备。`inspect` 每个 split 先看 1,000 组；`--max-feeds 0` 才是全量检查。

```bash
DATA=data/competition
python -m avito_5090 inspect --data "$DATA" --max-feeds 1000 --output runs/inspect.json
python -m avito_5090 train --data "$DATA" --config configs/ep6_single_cos7.yaml --output runs/cos7
python -m avito_5090 evaluate --data "$DATA" --split val --checkpoint runs/cos7/best.pt --output runs/cos7/val.json
```

4. 需要提交文件时，用测试集生成分数并对照模板检查键、行数和分数。**只生成本地文件，不自动提交。**

```bash
python -m avito_5090 predict --data "$DATA" --checkpoint runs/cos7/best.pt --template "$DATA/sample_submission.parquet" --output runs/cos7/pred.parquet
python -m avito_5090 check-submission --predictions runs/cos7/pred.parquet --template "$DATA/sample_submission.parquet"
```

| 文件 | 怎么用 |
|---|---|
| `best.pt` | 按验证集完整 NDCG 选出的推理权重；默认评估 EMA 权重 |
| `last.pt` | 恢复训练用，含优化器和随机状态；不能用 best.pt 续训 |
| `config.json`、`run.json`、`metrics.jsonl` | 实际参数、运行摘要、逐轮记录 |
| `val.json` | 独立评估结果；先核对组数、候选行数和正例数再比指标 |
| `pred.parquet` | `feed_id`、`item_id`、`score`，分数越高排得越靠前 |

> **本地文件边界**：诊断输出可能含候选、标签、用户键和本机路径。默认将数据留在 `data/`、运行文件留在 `runs/`，不要把目录、日志、检查点或逐行结果上传。只载入自己生成或可信来源的检查点。

## 模型怎么打分

举例：一个用户最近看过几辆公路车，但长期兴趣还包括家电。一条自行车广告与用户总体向量可能只有中等相似，和某条历史商品却十分接近。cos7 把这两个信号并排交给模型，不规定其中一个必须提高分数。

1. [数据处理](avito_5090/data/features.py)：读入 `f1…f5`，非有限值置零；将 128 维向量归一化，算候选与用户的点积、候选与有效历史的最大点积。没有有效历史时第二项为零。raw5 只少这两列，**并非去掉整个历史通路**。
2. [历史与候选](avito_5090/model.py)：每个模型在一次前向中对同一组历史只编码一次。不同广告在各层分别查询这份历史，再经 WukongLayer 与 FuseFFN 融合。候选间的自注意力不加候选位置编码，训练集展示位置 `pos` 不作为特征。
3. [得分与训练](avito_5090/losses.py)：列表上下文、各层点积和显式特征拼接送入评分头。对同一组有效候选做 softmax，再对该组所有正例的负对数概率取均值。不把别的请求里的广告当负例。无正例组的这项损失记零。
4. [评估](avito_5090/metrics.py)：`target` 只在训练和验证时用作标签。每组独立降序排分，同分时负例在前；二值增益、折扣 `1/log2(rank+1)`，除以理想排序得分后按组等权平均。无正例组 NDCG 计 1。完整 NDCG 是主指标，@10 和 @30 观察头部，不能混报。

## 从哪里改参数

| 入口 | 关键设置 |
|---|---|
| [raw5](configs/ep6_single_raw5.yaml) / [cos7](configs/ep6_single_cos7.yaml) | `peers=1`，`raw_candidate_features=true`；cos7 额外开启 `keep_candidate_cosines` |
| 模型容量 | `width=128`，`layers=6`，`heads=4`，历史与候选集合各 2 层 |
| 训练 | AdamW，`learning_rate=0.0003`，`weight_decay=0.0001`，`warmup_steps=100`，`ema_decay=0.999`，`seed=42` |
| 显存与并发 | `batch_size=64` 是上限；候选和注意力预算会继续缩小批次。约每 512 组做一次更新。显存不足先减批大小；进程通信受限时复制 YAML 并将 `workers` 改成 0 |
| 冒烟与参考 | [CPU 小配置](configs/smoke_cpu.yaml) 不代表正式模型；[双模型配置](configs/full_5090_listwise.yaml) 默认 3 轮，不是历史第 6 轮权重 |

查看[实验账本](docs/experiments.md)复现五维对照、难例筛选和补漏诊断。训练及推理入口在 [cli.py](avito_5090/cli.py)，状态管理在 [engine.py](avito_5090/engine.py)，[测试目录](tests/)包含合成夹具及指标边界测试。

### 常见问题

- **恢复中断**：普通训练用 `python -m avito_5090 train --data "$DATA" --resume runs/cos7/last.pt`。不要换数据或改批大小；难例训练必须再次指定原来的 `--tier-index-dir`。
- **只想用少量数据排查**：训练命令可加 `--max-train-feeds 256 --max-val-feeds 64`，改用新输出目录。子集指标不能与表中全量验证成绩比较。
- **为什么没有排行榜成绩？** 测试标签不公开。模板校验只能证明文件结构合格，不能证明线上表现。

## 来源与许可

基于 [UniDot 固定版本](https://github.com/linrongc/kdd26_unidot/tree/1399702006a1fc2f86329c8c6133f3f3ac1e6d0d) 的组件做推荐流适配。第三方模块保留[来源与提取范围](avito_5090/vendor/unidot/UPSTREAM.md)和 [MIT 许可](avito_5090/vendor/unidot/LICENSE)。该许可仅指相应上游代码，不替代比赛数据条款，也不自动涵盖其余项目文件。
