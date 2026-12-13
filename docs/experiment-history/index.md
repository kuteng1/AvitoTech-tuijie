# 后期实验目录索引

[回到总览](../experiment-history.md) · [明细 CSV](../../results/history/validation_records.csv) · [分支索引 CSV](../../results/history/variant_index.csv)

根据后期归档的 120 份目录级报告编制。日期是归档日期，不一定是启动时间。标题简记只用于定位；其中的“当时最佳”不是最终结论。每个目录可以包含多个模型、损失、复评或诊断。下方“目录级报告”表示未从同名运行直接配对轮末机器记录，不代表未运行。

## 2026-11-24

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `ar-laterank32-v1` | AR-LateRank32 V1（自回归生成式重排）第 1 轮 | 机器记录 2 行；已导出的完整 NDCG 最高 0.356431 |
| `itemrank-series` | ItemRank 系列实验归档 | 机器记录 46 行；已导出的完整 NDCG 最高 0.372404（ep5） |
| `logpos-learning-audit` | LogPos 学习动力学审计 | 目录级报告（合集、诊断、探针或融合独立口径） |
| `vector-diagnostics` | 原始向量诊断（实验 1 / 2 / 3） | 目录级报告（合集、诊断、探针或融合独立口径） |
## 2026-11-25

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `candidate-count-intervention` | 候选数量干预诊断（DotMLP2 ep6，纯推理） | 目录级报告（合集、诊断、探针或融合独立口径） |
| `effective-rank` | 有效秩审计：DotMLP2 vs FunctionalUserSlots（ep1 / ep2） | 目录级报告（合集、诊断、探针或融合独立口径） |
| `fus-variant-runs` | FUS 家族三支变体完整记录（DisjointHistory / FunctionalUserSlots / Hadamard） | 目录级报告（合集、诊断、探针或融合独立口径） |
| `history-qkv-diagnosis` | History Q/K/V 专项诊断（A / B / C / FUS，epoch 2） | 目录级报告（合集、诊断、探针或融合独立口径） |
| `itemrank-remainder` | ItemRank 20261125 剩余四支归档（feature64 / Frozen-RankAware / Transformer1 / SplitHistoryFuse） | 机器记录 15 行；已导出的完整 NDCG 最高 0.377543（ep5） |
| `joint-attn256` | A / B / C：Joint 头容量三支消融（Attn256 家族） | 机器记录 6 行；已导出的完整 NDCG 最高 0.370560（ep2） |
| `joint-rank-d-family` | JointRank-D 族：DotMLP2 是全系列第一个真正的 当时的项目最佳 | 机器记录 14 行；已导出的完整 NDCG 最高 0.377724（ep6） |
| `joint-rank-d2` | JointRank-D2（分阶段证据融合） | 机器记录 2 行；已导出的完整 NDCG 最高 0.367819（ep2） |
| `jointffn-no-null` | C2：JointFFN-NoNull（结果：比 C 更差） | 机器记录 3 行；已导出的完整 NDCG 最高 0.372775（ep3） |
| `score-fusion-bcde` | LogPos 分数融合与联合排序（方案 B / C / D / E） | 机器记录 8 行；已导出的完整 NDCG 最高 0.369423（ep2） |
## 2026-11-26

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `dotmlp2-muon-bce01` | DotMLP2-Muon-BCE01：把最好配方套回原版 DotMLP2，成为新 当时的项目最佳 | 机器记录 6 行；已导出的完整 NDCG 最高 0.380287（ep5） |
| `full-train-val-buckets` | 全量 train/val 分桶评估：FUS-Muon-BCE vs 新 DotMLP2（Muon+BCE） | 目录级报告（合集、诊断、探针或融合独立口径） |
| `fus-hardgate-top50` | FUS-Muon-BCE-HardGate-Top50：困难例确实提升，但代价落在最容易的四分之一 | 机器记录 5 行；已导出的完整 NDCG 最高 0.378580（ep5） |
| `fus-muon-sota` | FUS-Muon：换优化器（Muon + AdamW）成为全系列新 当时的项目最佳 | 机器记录 6 行；已导出的完整 NDCG 最高 0.378567（ep5） |
| `fus-preference-attention` | FUS-Muon-BCE01 + PreferenceAttention：偏好监督在 5 轮预算内是负收益（最佳 0.377692） | 机器记录 5 行；已导出的完整 NDCG 最高 0.377692（ep4） |
| `fus-wukong-full-mlp-hardgate50` | FUS-Wukong16×64-Full-MLP-HardGate50：全宽拼接在 ep2–ep4 稳定领先压缩版，但 ep5 被反超；最终 0.378848 | 机器记录 5 行；已导出的完整 NDCG 最高 0.378848（ep4） |
| `fus-wukong-mlp-hardgate50` | FUS-Wukong16×64 + 非线性融合 + HardGate50：ep5 反超母版，学习率重置再加 +0.000182，仍差 当时的项目最佳 0.000417 | 机器记录 11 行；已导出的完整 NDCG 最高 0.379870（ep2） |
| `fus-wukong16x64` | FUS-Wukong16×64（无 HardGate）：ep1 大幅领先，之后转负，ep4 −0.000571 | 机器记录 4 行；已导出的完整 NDCG 最高 0.377660（ep4） |
| `hardgate-and-bce-scan` | HardGate 与 BCE 权重扫描（0.05 / 0.1 / 0.2） | 机器记录 9 行；已导出的完整 NDCG 最高 0.377372（ep3） |
| `muon-loss-variants` | FUS-Muon 损失对照（B/C/D/E）：BCE 0.1 以 0.380243 再破 当时的项目最佳 | 机器记录 16 行；已导出的完整 NDCG 最高 0.380243（ep6） |
## 2026-11-27

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `full-feature-lgbm-probe` | 全量 68 字段 LightGBM 探针：33 个字段零增益（限该探针） | 目录级报告（合集、诊断、探针或融合独立口径） |
| `fus-ema-inference` | FUS-Muon-BCE-EMA-Inference：同配置复现实验 + 五种 EMA/raw 权重混合 | 机器记录 8 行；已导出的完整 NDCG 最高 0.379864（ep7） |
| `fus-layer-probe-full3` | FUS 逐层线性/MLP 探针：最后一层 128 维线性即达母版 99.98 % | 目录级报告（合集、诊断、探针或融合独立口径） |
| `fus-muon-bce-time256-maxfusion` | FUS-Muon-BCE-Time256-MaxFusion：ep1 唯一越过母版，但两轮内被反超（峰值 0.376780） | 机器记录 5 行；已导出的完整 NDCG 最高 0.376780（ep4） |
| `fus-muon-bce-time256-swiglu` | FUS-Muon-BCE-Time256-SwiGLU：峰值 0.376690，Time256 家族最弱的一支 | 机器记录 8 行；已导出的完整 NDCG 最高 0.376690（ep6） |
| `fus-muon-bce-time256-userhistory` | FUS-Muon-BCE-Time256-UserHistory：Time256 家族最强的一支，峰值 0.378607（仍负收益） | 机器记录 8 行；已导出的完整 NDCG 最高 0.378607（ep6） |
| `fus-muon-bce-time256` | FUS-Muon-BCE-Time256：时间特征升到 256 维仍是负收益（最佳 0.377498） | 机器记录 5 行；已导出的完整 NDCG 最高 0.377498（ep4） |
| `fus-muon-bce01-absolute8` | FUS-Muon-BCE-Absolute8（自身绝对表达 8 维，不做候选间比较）：峰值 0.379041（母版 -0.001202） | 机器记录 6 行；已导出的完整 NDCG 最高 0.379041（ep6） |
| `fus-muon-bce01-explicit5` | FUS-Muon-BCE-Explicit5：显式特征 1,280 权重，峰值 0.378835（母版 -0.001408） | 机器记录 6 行；已导出的完整 NDCG 最高 0.378835（ep5） |
| `fus-muon-bce01-explicit9-early` | FUS-Muon-BCE-Explicit9-early（全早融合）：峰值 0.379112，距母版 -0.001131 | 机器记录 5 行；已导出的完整 NDCG 最高 0.379112（ep4） |
| `fus-muon-bce01-explicit9-routed` | FUS-Muon-BCE-Explicit9-routed（分散路由）：峰值 0.378930，距母版 -0.001313 | 机器记录 5 行；已导出的完整 NDCG 最高 0.378930（ep4） |
| `fus-muon-bce01-explicit9` | FUS-Muon-BCE-Explicit9（续训至 8 轮）：峰值 0.379628，距母版 -0.000615 | 机器记录 8 行；已导出的完整 NDCG 最高 0.379628（ep6） |
| `fus-muon-bce01-history128-diverse-maxpool` | FUS-Muon-BCE-History128-DiverseMaxPool：峰值 0.378564（母版 -0.001679） | 机器记录 6 行；已导出的完整 NDCG 最高 0.378564（ep5） |
| `fus-muon-bce01-history256-diverse-maxpool` | FUS-Muon-BCE-History256-DiverseMaxPool：峰值 0.378003（母版 -0.002240） | 机器记录 5 行；已导出的完整 NDCG 最高 0.378003（ep4） |
| `fus-muon-bce01-history256` | FUS-Muon-BCE-History256：峰值 0.377611（母版 -0.002632） | 机器记录 6 行；已导出的完整 NDCG 最高 0.377611（ep5） |
| `fus-muon-bce01-no-tier1` | FUS-Muon-BCE-NoTier1（剔除最难 25 % 训练样本）：峰值 0.378321，距母版 -0.001922 | 机器记录 7 行；已导出的完整 NDCG 最高 0.378321（ep6） |
| `fus-muon-bce01-relative16` | FUS-Muon-BCE-Relative16（学习式竞争轴 + 相对/差异信号）：峰值 0.379363（母版 -0.000880） | 机器记录 6 行；已导出的完整 NDCG 最高 0.379363（ep6） |
| `fus-muon-bce01-relative8` | FUS-Muon-BCE-Relative8（只保留有符号相对优势 8 维）：峰值 0.379358（母版 -0.000885） | 机器记录 6 行；已导出的完整 NDCG 最高 0.379358（ep6） |
| `fus-ndcg-focal` | FUS-Muon-BCE + NDCG-Focal（β=.25, γ=1）：焦点加权在 6 轮预算内是负收益（最佳 0.376524） | 机器记录 6 行；已导出的完整 NDCG 最高 0.376524（ep5） |
| `fus-preference-local-top4` | FUS-Preference-Local-Top4：局部 top4 槽位建模在 ep3/ep4/ep5 连续领先父版（最佳 0.378121） | 机器记录 6 行；已导出的完整 NDCG 最高 0.378121（ep5） |
| `lgbm-hard-tier1-probe` | 难例（Tier1）LightGBM 字段探针：structure 组 22 % → 46 %，时间/事件/概率组归零 | 目录级报告（合集、诊断、探针或融合独立口径） |
| `lgbm-hard-tier2-probe` | 难例 Tier2（次难 25 %）单独探针：relative 组涨到 39 %，模型专化反而变差 | 目录级报告（合集、诊断、探针或融合独立口径） |
| `lgbm-probe-depth` | LightGBM 加深实验：10 → 25 → 32 棵，NDCG 0.347913 → 0.356942 → 0.357810 | 目录级报告（合集、诊断、探针或融合独立口径） |
## 2026-11-29

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `dotmlp2-action-posbias` | DotMLP2-Muon-BCE + ActionBias + PositionBias | 机器记录 5 行；已导出的完整 NDCG 最高 0.378356（ep4） |
| `dotmlp2-fhq-hyformer2` | FHQ-FFN128 + HyFormer 风格两层 decoding/boosting | 机器记录 5 行；已导出的完整 NDCG 最高 0.377949（ep4） |
| `dotmlp2-fhq` | DotMLP2 + ActionBias + PositionBias + Functional History Query (FHQ) | 机器记录 6 行；已导出的完整 NDCG 最高 0.377848（ep5） |
| `dotmlp2-h-candidate-linear-silu-postattn` | DotMLP2 + Difference-H + CandidateLinear + SiLU PostAttention | 机器记录 6 行；已导出的完整 NDCG 最高 0.377756（ep5） |
| `dotmlp2-h-candidate-linear` | DotMLP2-Muon-BCE + Difference-H + CandidateLinear | 机器记录 5 行；已导出的完整 NDCG 最高 0.378671（ep4） |
| `dotmlp2-h-silu-action-posbias` | DotMLP2 + Difference-H + CandidateLinear + SiLU PostAttention + ActionBias + PositionBias | 机器记录 6 行；已导出的完整 NDCG 最高 0.378488（ep5） |
| `dotmlp2-h-silu-postattn-actionbias` | DotMLP2 + Difference-H + CandidateLinear + SiLU PostAttention + ActionBias | 机器记录 6 行；已导出的完整 NDCG 最高 0.378273（ep5） |
| `dotmlp2-noabs` | DotMLP2-Muon-BCE-NoAbs（去掉 Direct 的逐元素绝对差） | 机器记录 6 行；已导出的完整 NDCG 最高 0.379561（ep5） |
## 2026-11-30

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `dotmlp2-cross-transformer` | DotMLP2-Muon-BCE01-CrossTransformer（一层 cross-transformer 替代裸历史拼接） | 机器记录 6 行；已导出的完整 NDCG 最高 0.377389（ep6） |
## 2026-12-01

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `dotmlp2-differential-attention` | DotMLP2-Muon-BCE01-Differential-Attention（差分注意力）— 5 轮早停，NDCG 差 −0.001121 但 @10 峰值反超 | 机器记录 5 行；已导出的完整 NDCG 最高 0.379166（ep4） |
| `dotmlp2-headpref32-beam` | DotMLP2-Muon-BCE01-HeadPref32-Beam（结构化束搜索排序）— 中止，仅 1 轮 | 机器记录 1 行；已导出的完整 NDCG 最高 0.351952（ep1） |
| `dotmlp2-headpref32-prefix` | DotMLP2-Muon-BCE01-HeadPref32-PrefixSearch（近线性前缀饱和交换搜索）— 3 轮早停 | 机器记录 3 行；已导出的完整 NDCG 最高 0.359825（ep2） |
| `dotmlp2-headpref32` | DotMLP2-Muon-BCE01-HeadPref32（检索头原生偏好 + 16 头扩张） | 机器记录 5 行；已导出的完整 NDCG 最高 0.376166（ep4） |
| `dotmlp2-jmpcr32` | DotMLP2-Muon-BCE01-JMPCR32（联合多偏好消费，替代候选自注意力） | 机器记录 6 行；已导出的完整 NDCG 最高 0.377224（ep5） |
| `dotmlp2-joint774-history-revisit` | DotMLP2-Joint774-History-Revisit — 7 轮早停 | 机器记录 7 行；已导出的完整 NDCG 最高 0.379159（ep6） |
| `dotmlp2-joint774-independent-kv` | DotMLP2-Joint774-Independent-KV（Item 条件检索用独立 K/V）— 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.379766（ep5） |
| `dotmlp2-joint774-pref6-voting` | DotMLP2-Joint774-Pref6-Voting（六偏好全宽投票）— 6 轮早停，**不如它的父版 Joint774** | 机器记录 6 行；已导出的完整 NDCG 最高 0.377355（ep5） |
| `dotmlp2-joint774-wide256-noattn` | DotMLP2-Joint774-Wide256-NoAttn — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.376800（ep5） |
| `dotmlp2-parallel-history-match-joint774` | DotMLP2-Muon-BCE01-Parallel-History-Match-Joint774（加法式 Joint774）— 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.380327（ep5） |
| `dotmlp2-parallel-history-match` | DotMLP2-Muon-BCE01-Parallel-History-Match（替换式 Joint517）— 7 轮早停 + ep8 续训验证 | 机器记录 8 行；已导出的完整 NDCG 最高 0.379961（ep6） |
## 2026-12-02

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `dotmlp2-joint774-bce02` | DotMLP2-Joint774-bce02 — 5 轮早停 | 机器记录 5 行；已导出的完整 NDCG 最高 0.379835（ep4） |
| `dotmlp2-joint774-directional-localconv` | DotMLP2-Joint774-Directional-LocalConv4 — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.379973（ep5） |
| `dotmlp2-joint774-gated-history` | Joint774-GatedHistory (Version A) | 机器记录 6 行；已导出的完整 NDCG 最高 0.380634（ep5） |
| `dotmlp2-joint774-masked-history-gated-history` | Joint774-Masked-History-GatedHistory (Version B) | 机器记录 5 行；已导出的完整 NDCG 最高 0.380885（ep4） |
| `dotmlp2-joint774-masked-history` | DotMLP2-Joint774-Masked-History-Recovery — 5 轮早停 | 机器记录 5 行；已导出的完整 NDCG 最高 0.380622（ep4） |
| `dotmlp2-joint774-masked-request-moe4` | Joint774-Masked-Request-MoE4 | 机器记录 6 行；已导出的完整 NDCG 最高 0.381009（ep5） |
| `dotmlp2-joint774-masked-userffn1024-request-moe4` | Joint774-Masked-UserFFN1024-Request-MoE4 | 机器记录 6 行；已导出的完整 NDCG 最高 0.379407（ep5） |
| `dotmlp2-joint774-masked-userffn1024` | Joint774-Masked-UserFFN1024 | 机器记录 6 行；已导出的完整 NDCG 最高 0.381127（ep5） |
| `dotmlp2-joint774-piecewise-numeric` | DotMLP2-Joint774-Piecewise-Numeric — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.379040（ep5） |
| `dotmlp2-joint774-wide256-attn` | DotMLP2-Joint774-Wide256-Attn — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.379174（ep5） |
| `dotmlp2-joint774-wide256-noattn-dualffn1024` | DotMLP2-Joint774-Wide256-NoAttn-DualFFN1024 — 5 轮早停 | 机器记录 5 行；已导出的完整 NDCG 最高 0.375768（ep4） |
| `dotmlp2-joint774-wide256-noattn-userffn1024` | DotMLP2-Joint774-Wide256-NoAttn-UserFFN1024 — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.377319（ep5） |
| `dotmlp2-joint838-fourcomponent-aux-query-attn` | Joint838-FourComponent-AuxQueryAttention | 机器记录 6 行；已导出的完整 NDCG 最高 0.382859（ep5） |
| `dotmlp2-joint838-top4max-wide256-noattn` | DotMLP2-Joint838-Top4Max-Wide256-NoAttn — 5 轮早停 | 机器记录 5 行；已导出的完整 NDCG 最高 0.376931（ep4） |
| `dotmlp2-joint838-wide256-attn-fourcomponent` | Joint838-Wide256-Attn-FourComponent | 机器记录 5 行；已导出的完整 NDCG 最高 0.380803（ep4） |
| `dotmlp2-wide256-attn-bilinear3pair` | DotMLP2-Wide256-Attn-Bilinear3Pair — 7 轮早停 | 机器记录 7 行；已导出的完整 NDCG 最高 0.379270（ep6） |
| `dotmlp2-wide256-attn-gated-history` | GatedHistory-Attn | 机器记录 6 行；已导出的完整 NDCG 最高 0.380926（ep5） |
| `dotmlp2-wide256-attn-request-moe4` | DotMLP2-Wide256-Attn-Request-MoE4 — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.380178（ep5） |
| `dotmlp2-wide256-attn-triple-interaction` | TripleInteraction-Attn | 机器记录 6 行；已导出的完整 NDCG 最高 0.379144（ep5） |
| `dotmlp2-wide256-noattn-bilinear3pair` | DotMLP2-Wide256-NoAttn-Bilinear3Pair — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.377690（ep5） |
| `dotmlp2-wide256-noattn-historyencoder256` | DotMLP2-Wide256-NoAttn-HistoryEncoder256 — 6 轮早停 | 机器记录 6 行；已导出的完整 NDCG 最高 0.377164（ep5） |
| `userffn1024-request-moe4-conditional-chain` | UserFFN1024 + Request-MoE4 实验链与无 MoE 新版队列 | 目录级报告；精确成绩见分期说明，不填未核实数 |
## 2026-12-03

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `dotmlp2-joint774-masked-userffn1024-request-moe4-history256` | Joint774-Masked-UserFFN1024-Request-MoE4-HistoryEncoder256 | 机器记录 6 行；已导出的完整 NDCG 最高 0.382421（ep5） |
| `dotmlp2-joint838-fourcomponent-aux-query-attn-uniqueness-moe4` | Joint838 FourComponent AuxQueryAttention Uniqueness MoE4 | 机器记录 6 行；已导出的完整 NDCG 最高 0.383519（ep5） |
| `dotmlp2-joint838-fourcomponent-aux-query-attn-uniqueness` | Joint838 FourComponent AuxQueryAttention Uniqueness | 机器记录 5 行；已导出的完整 NDCG 最高 0.381750（ep4） |
| `dotmlp2-joint838-masked-userffn1024-request-moe4-history256-top4max-aux-query-attn-uniqueness` | Joint838 MoE4 History256 Top4Max AuxQueryAttention Uniqueness | 机器记录 6 行；已导出的完整 NDCG 最高 0.380675（ep5） |
| `dotmlp2-joint838-masked-userffn1024-request-moe4-history256-top4max-aux-query-attn` | Joint838 MoE4 History256 Top4Max AuxQueryAttention | 机器记录 6 行；已导出的完整 NDCG 最高 0.379525（ep5） |
| `dotmlp2-joint966-fourcomponent-aux-itemtrajectory32` | Joint966 FourComponent Aux ItemTrajectory32 | 机器记录 6 行；已导出的完整 NDCG 最高 0.382283（ep5） |
| `ensemble-moe4-itemtraj` | MoE4 + ItemTrajectory32 分数级集成（val） | 目录级报告（合集、诊断、探针或融合独立口径） |
| `moe4-concat-score512` | Joint838-MoE4-ConcatScore512（负结果） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382567（ep4） |
| `moe4-restored-fus` | Joint838-MoE4-Restored-FUS（恢复功能用户槽） | 报告表回录 5 行；最高 0.380604（ep5） |
| `moe4-top4-evidence-fusion` | Joint838-MoE4-Top4-EvidenceFusion（增加可学习的 Top4 证据残差） | 报告表回录 5 行；最高 0.382057（ep4） |
| `sota-posttrain-eval-protocol` | 当时的项目最佳 训练后迁移评估协议 | 目录级报告（合集、诊断、探针或融合独立口径） |
| `sota-posttrain-eval` | 当时的项目最佳 训练集迁移评估 | 目录级报告（合集、诊断、探针或融合独立口径） |
## 2026-12-04

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `moe4-candidate-router` | Joint838-MoE4-CandidateRouter（负结果） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.381326（ep5） |
| `moe4-category-listwise` | Joint838-MoE4-CategoryListwise（负结果，ep1–ep4 全正） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382216（ep4） |
| `moe4-concat-score1024` | Joint838-MoE4-ConcatScore1024 / Wide1024（NDCG 最接近 当时的项目最佳，@10+@30 双超） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382926（ep5） |
| `moe4-directglu680` | Joint838-MoE4-DirectGLU680（负结果，但 ep3/ep4 双正） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382763（ep4） |
| `moe4-dual-aux` | Joint838-MoE4-DualAux（K=2 辅助路径，负结果） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382110（ep5） |
| `moe4-glu64` | Joint838-MoE4-GLU64（目前最好的变体，仍略低于 当时的项目最佳） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.383230（ep5） |
| `moe4-headdrop` | Joint838-MoE4-HeadDrop（NDCG 微负 −0.000615，@30 几乎打平） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382904（ep5） |
| `moe4-joint-bypass128` | Joint838-MoE4-JointBypass128（NDCG 小负，@10 最高） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382524（ep5） |
| `moe4-local-key` | Joint838-MoE4-LocalKey（负结果 −0.001601，@10 中段领先） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.381917（ep5） |
| `moe4-log-softrank` | Joint838-MoE4-LogSoftRank（负结果） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.381556（ep4） |
| `moe4-null-mass` | Joint846-MoE4-NullMass（NDCG −0.000769，@10 打平） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382750（ep5） |
| `moe4-repeat-mass` | Joint838-MoE4-RepeatMass（负结果） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382136（ep5） |
| `moe4-triple-aux` | Joint838-MoE4-TripleAux（K=3，A1=0.3，负结果） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382271（ep4） |
| `moe4-user-conditioned-value` | Joint838-MoE4-UserConditionedValue（负结果） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382432（ep5） |
## 2026-12-05

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `bypass128-linears` | Bypass128 五条 LinearSkip 旁路 + 三路合并（2026-12-05） | 目录级报告；精确成绩见分期说明，不填未核实数 |
## 2026-12-06

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `directlinear-aux-attention-only` | DirectLinear + AuxAttentionOnly（scheme B） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382528（ep4） |
| `directlinear-context-recovery` | DirectLinear + Context-Recovery（visible-context decoder） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.383697（ep5） |
| `directlinear-main-prehistory-attention` | DirectLinear + Main PreHistory Attention | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382990（ep5） |
## 2026-12-07

| 版本或主题 | 主要改动 / 核查主题 | 证据与目录内完整验证记录 |
|---|---|---|
| `directlinear-scorelinear` | Bypass128 + DirectLinear + ScoreLinear（1+3 干净叠加） | 报告表回录 5 行；已导出的完整 NDCG 最高 0.382914（ep5） |

分支索引只保留变体名和最后更新日；同名不同枝或没有运行记录的实现不计入全量验证最高。原始路径、提交者、账号、逐候选结果与运行指纹不发布。
