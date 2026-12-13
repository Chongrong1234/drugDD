# LaMDiff Engineering & Official-Protocol Fair Comparison Specification (SPEC.md)

## Role & Mission
端到端设计、编码实现、验证并全量执行 **`LaMDiff`** 科研实验工程：以**全流程混合离散-连续扩散/流匹配（Hybrid Discrete MDLM + Riemannian Torus Flow Matching + Offline Min-Max Diffusion-DPO + Composable CFG）**为核心生成范式，严格对齐 *Nature Communications* (2026) **LaMGen** (`10.1038/s41467-026-71737-w`) 的**官方训练边界与四大公开评测协议**，实现跨范式的 100% 公平、严谨对标。

---

## 1. Strict Guardrails & Fair-Comparison Contracts (公平对标与防泄漏红线)

1. **红线 1（纯蛋白序列条件输入 & 全长无截断特征）**：
   - 模型输入侧严禁引入任何蛋白质 3D 口袋原子坐标，仅接收蛋白质氨基酸全长序列的冻结 **ESM-C 600M (`1152`-d, `L <= 1536` 全序列无中心截断)** 残基级表征 $H_{p_k} \in \mathbb{R}^{L_k \times d_{\text{esmc}}}$（单模型通配可变靶点数 $K \ge 1$）；
   - **推理条件公平性（Dual-Mode Evaluation）**：在与主流方案（`LaMGen`、`DualDiff`、`AIxFuse`、`MARS`、`REINVENT 2.0`、`RationaleRL`）对比的所有主基准表中，必须默认汇报 **`LaMDiff (Seq-Only)`**（`force_drop_props=True`，不输入目标 QED/SA/MW 数值，分子长度从 Stage 1 经验长度先验分布 $p_{\text{train}}(L)$ 盲采样）；同时单独汇报 **`LaMDiff (+Guided CFG)`** 展示扩散模型无需重训的多目标引导能力。
2. **红线 2（官方靶点级隔离与零数据泄漏铁律）**：
   - **Stage 1 外部先验隔离**：严格使用外部公开 **GEOM-Drugs**（`~292,000` 个药物分子构象）预训练 3D 化学与扭转先验，禁止复用 MTD2025 自身冒充 Stage 1；
   - **Stage 2 官方 3,937 训练靶点边界**：严格遵循 `cholin01/LaMGen` 官方 `cluster_2targets.csv` 的 **3,937 训练基础靶点 / 74 独立测试靶点** 边界（同步过滤 `cluster_3targets.csv`），确保与 **Test Set 1（20 对外部 OOD 低同源靶点，`SeqID < 0.4`）** 靶点零重叠、与 **Test Set 2（10 对留出混合同源靶点）** 及 **`JNK3/GSK3β`（`P53779/P49841`）** 靶点对零重叠；
   - **官方 37 个实验活性分子去污染**：针对 *Nat. Commun.* (2026) Supplementary Table 5 的**真实 37 个肿瘤多靶点实验活性抑制剂**（`EGFR/HER2` 11 个、`PI3K/mTOR` 17 个、`LSD1/HDAC6` 8 个、`EGFR/HER2/VEGFR2` 1 个）及所有测试集参考活性配体，从 Stage 1 与 Stage 2 训练集中彻底剔除所有精确匹配、Bemis-Murcko 骨架一致或 Morgan 指纹（`r=2, 2048 bits`）Tanimoto $\ge 0.6$ 的分子，输出完整审计报告 `data_leakage_audit.json`。
3. **红线 3（无泄漏 Stage 3 离线 Min-Max Diffusion-DPO）**：
   - 严禁使用任何引用测试集活性分子指纹的 2D 启发式代理打分器；
   - 离线偏好对 $(x^w \succ x^l \mid \{P_k\})$ 仅在 **3,937 训练靶点内部**，利用该训练靶点自身的真实晶体受体 3D Vina 对接得分 + RDKit `QED/SA` 木桶效应效用构造。
4. **红线 4（官方统一对接裁判与 3D 构象物理验证，严禁静默代理回退）**：
   - 严禁在真实评测中静默回退到任何 2D surrogate 公式；
   - 受体采用 **OpenBabel / ADFR AutoDock4 规范 pH 7.4 极性加氢（`HD`/`OA`/`NA`/`SA`/催化辅因子 `FAD`/`Zn2+` 保留）** + 共晶配体质心 $20 \times 20 \times 20\,\text{\AA}^3$ 搜索框（`exhaustiveness=8`）+ 真实 C++ AutoDock Vina / QVina2 3D 对接（输出亲和力与 3D 结合姿态质心距离 $d$）；
   - 3D 构象质量采用行业标准 **PoseBusters 通过率**、**力场弛豫前后重原子 RMSD** 及 **二面角分布 JSD**（辅以 `w/o Torus Flow Matching` 消融），2D `Novelty` 与 `Train Similarity` 在去重后针对 **100% 全量训练分子集** 计算。

---

## 2. Official Four-Arena Benchmark Protocol (四大标准考场 + Diffusion 独有选择性考场)

1. **Arena 1 — Official Test Set 1 (OOD Unseen Dual-Target, 20 Pairs, `SeqID < 0.4`)**：
   - 每对靶点生成 **100 个分子**（共 2,000 分子），取 **Top-50 对接分子均值/中位数** 与全集 `Max Vina`、`Dual <-8 kcal/mol`、`QED`、`SA`、**PoseBusters**、`Latency (s/mol)`，正面对比 **`LaMGen`**、**`LaMGen w/o 3D`** 与 **`DualDiff`** 官方结果。
2. **Arena 2 — Official Test Set 2 (Hybrid Homology Holdout, 10 Pairs, `<0.4` + `>0.8`)**：
   - 每对靶点生成 **1,000 个分子**（共 **10,000 分子**），评估 `Validity`、`IntDiv`、`Train Sim`、`QED`、`SA`、双靶点结合亲和力均值与 `Dual <-8 / <-9 kcal/mol` 命中率，正面对比 **`LaMGen`** 官方 10,000 分子基准。
3. **Arena 3 — Official `JNK3 / GSK3β` Dual-Target Benchmark (Table 1 Protocol)**：
   - 零样本 **`LaMDiff (Zero-Shot)`** 与在官方 `ft_dataset.csv` 微调的 **`LaMDiff-FT`** 各采样候选池并按协议评测唯一分子：`Validity`、`Diversity`、`USR QED`、`USR SA`、**`USR Docking`（同时超越双靶点活性均值阈值且双口袋结合姿态质心距离 $d < 4.0\,\text{\AA}$）** 与 **`Success Rate`**，正面对比 **`AIxFuse`、`MARS`、`REINVENT 2.0`、`RationaleRL`、`LaMGen`、`LaMGen-FT`**。
4. **Arena 4 — Realistic Dual & Triple-Target Oncology Systems (`EGFR/HER2`, `PI3K/mTOR`, `LSD1/HDAC6`, `EGFR/HER2/VEGFR2`)**：
   - 严格剔除 Supplementary Table 5 全部 37 个实验活性分子，每体系大规模采样，评测 `Top-10% Max Vina`、`Max Vina`、`Mean Vina`、活性骨架重现与新骨架跃迁率，正面对比 **`LaMGen`** 官方源数据。
5. **Arena 5 — Diffusion-Unique Capability: Zero-Shot Off-Target Avoidance & Ablations**：
   - `EGFR + HER2` 正靶点 + `JAK2 + hERG (7CN1)` 零样本负向脱靶规避（`Composable CFG` vs. `No Negative Guidance` vs. `Generate-then-Filter`）以及严格单变量重训消融实验。
