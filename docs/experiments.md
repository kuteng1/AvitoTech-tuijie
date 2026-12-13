# EP6 三组对照：显式特征与难例训练

[返回项目说明](../README.md) · [评估实现](../avito_5090/metrics.py) · [补漏计算](../avito_5090/pdndcg.py)

结论：两个余弦特征让完整 NDCG 提高 0.017934；只训难例虽然多补回 368 个正例，但完整 NDCG 下降 0.024122。

这份账本只讲这三组可复现的 EP6 对照。项目后来还做了 ItemRank、DotMLP2、MoE4、DirectLinear 等，见[完整实验史](experiment-history.md)。以下为 2026-11-22 归档的离线结果。原始权重及细粒度样本不分发；本次整理未使用比赛数据复训。评估沿用官方拆分，不从 train 随机切出新的验证集。

| 切分 | 推荐组 | 候选行 | 用途 |
|---|---:|---:|---|
| train | 3,151,208 | 246,745,836 | 建词表、训练，另可自评以选择难例 |
| val | 14,423 | 1,389,971 | 21,983 个正例；选权重及下文对比 |
| test | 28,595 | 2,904,806 | 只生成预测，不参与上述选型 |

## A. 给显式特征加两个余弦值

五维和七维都用同一套历史与列表编码，单模型、单轮、同一评估口径。下列命令假设已按 [README](../README.md) 跑完 cos7：

```bash
DATA=data/competition
python -m avito_5090 train --data "$DATA" --config configs/ep6_single_raw5.yaml --output runs/raw5
python -m avito_5090 evaluate --data "$DATA" --checkpoint runs/raw5/best.pt --split val --output runs/raw5/val.json
```

| 变更：raw5 → cos7 | 原值 | 新值 | 绝对变化 |
|---|---:|---:|---:|
| NDCG | 0.347364 | 0.365298 | +0.017934 |
| NDCG@10 | 0.212709 | 0.236805 | +0.024096 |
| NDCG@30 | 0.283550 | 0.305757 | +0.022207 |

为什么值得试：第一列余弦给出用户整体相似度，第二列保留一条很像的历史商品，不被长历史的平均值冲淡。**未分别移除这两列做复验**，不能据此给某一列单独归功。最大相似度也可能放大偶然匹配。

## B. 只训两档难例：补漏提高，整体下降

在 **train** 上用完整 cos7 的权重计算逐组 NDCG@30；筛选时不看验证和测试标签。这个分数是模型在自己训练数据上的表现，不是无偏的样本难度。第一档是零分；其他组按非零得分的经验三分位划分，同分不拆开。只保留第一档和最低的非零档。

| 档位 | 历史条件 | 组数 | 候选行 |
|---|---|---:|---:|
| 1：Top 30 未命中 | = 0 | 620,468 | 97,354,349 |
| 2：低分 | > 0 且 ≤ 约 0.278943 | 852,223 | 79,657,426 |
| 合计 | 占全部训练组约 46.7% | **1,472,691** | **177,011,775** |

**算术更正**：旧摘要把合计少写了 1,000,000。以上合计是两档清单相加，与当次训练计数相同，不是重复行造成的差异。

公开版补了[分档入口](../avito_5090/build_tiers.py)，由你的训练评分重新确定阈值，不硬编码 0.278943。它只保存两档索引和计数，不把全量候选复制一遍。即使同种子，精度和硬件差异仍可能改变划分。

```bash
python -m avito_5090.build_tiers --data "$DATA" --checkpoint runs/cos7/best.pt --output runs/tiers
python -m avito_5090 train --data "$DATA" --config configs/ep6_single_cos7.yaml --tier-index-dir runs/tiers --output runs/hard
python -m avito_5090 evaluate --data "$DATA" --checkpoint runs/hard/best.pt --split val --output runs/hard/val.json
```

先核对 `runs/tiers/manifest.json` 的档内组数与 `runs/hard/run.json` 的 `history[0].feeds`。这是从头训练，不是用 cos7 的权重微调。训练器先生成完整训练词表，筛选只作用于训练输入；学习率计划仍按全量组数估算，因此两组实际优化步数和走过的学习率区间不同，不能把差异全部归因于样本难度。

| 变更：cos7 全量 → 两档 | 全量 | 两档 | 绝对变化 |
|---|---:|---:|---:|
| NDCG | 0.365298 | 0.341176 | −0.024122 |
| NDCG@10 | 0.236805 | 0.204919 | −0.031886 |
| NDCG@30 | 0.305757 | 0.276847 | −0.028910 |
| PΔNDCG@30 | 0.044158 | 0.056295 | +0.012137 |
| Rescue@30 | 14.25% | 18.97% | +4.72 个百分点 |
| 补回正例 | 1,112 | 1,480 | +368 |

## C. 为什么补回了更多正例，整体反而更差？

PΔNDCG@30、Rescue@30 和补回正例数使用同一个**固定参照模型**（本项目早期 18 维双 Peer EP6 第 6 轮，不是 raw5 或 cos7）。它把验证集的 7,802 个正例排在各自组的前 30 名之外。全量和两档模型都与这同一参照比较，分母相同。

- **Rescue@30** = 参照模型排在 30 名外、被当前模型拉回前 30 名的正例数 / 7,802。换参照时分母重算；没有漏排正例则返回 `null`。
- **PΔNDCG@30** 对每个正例只算折扣增益的正部分，除以组内 IDCG@30 后，在有正例的组间等权平均。排到 30 名外的折扣为零。
- 如果一个正例从第 50 到第 10，另一个从第 1 到第 50，两个补漏指标都只奖励前一个变化。普通 NDCG 会同时计算后一个损失。因此补漏分数不能取代主指标，也不能说明融合一定有效。

没有分发当年的参照权重。以下示例改用你自己训练的 cos7 作为参照，以演示计算方法，**不是历史表最后三行的等值复现**。想比较多个模型时，保持 `--reference` 不变。可选依赖 `compare` 需要 pandas。

```bash
python -m avito_5090 evaluate --data "$DATA" --checkpoint runs/cos7/best.pt --split val --diagnostics runs/diag-cos7
python -m avito_5090 evaluate --data "$DATA" --checkpoint runs/hard/best.pt --split val --diagnostics runs/diag-hard
python -m avito_5090.compare --reference runs/diag-cos7/candidates.parquet --candidate runs/diag-hard/candidates.parquet --output runs/delta.json
```

对比会按 `feed_id + item_id` 和标签对齐；重复键或内容不一致会停止。诊断文件含逐行信息，**不要上传**。合成数据候选不足 30 个，通常看不到补漏，边界情况由 [指标测试](../tests/test_pdndcg.py) 单独覆盖。

## 复现边界

- 这是一组历史单轮、单种子成绩，没有多次随机重复或统计显著性的证据。这里展示的是可比对照，不是对所有尝试做最高分排名。
- 公开版保留模型、训练和评价主路径，增加 CPU 小配置、分档生成与严格的对比键检查；未附原始运行目录、第三方比赛基线或其他架构实验。
- 首先复核评估组数与标签，再比较指标；分档有差异时先比阈值和两档样本数。训练集自评只用于选档，不是泛化成绩。
