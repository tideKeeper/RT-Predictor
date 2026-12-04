# 模型卡：SX-0332（sciex332）

- 方法：《332. 大体积进样直接检测水中247种PPCPs及农药残留的LC-MS/MS快速筛查和定量方法》
- 品牌 / 环境等级：SCIEX / E3
- 化合物：211 条，RT 0.58–11.84 min
- 数据剔除：源文档 RT 行 251 → 唯一结构 212 → 入包 211（明细见 exclusions.csv）
- 环境：柱 Phenomenex Kinetex F5；pH 2.6 （inferred，inferred: 甲酸 0.1%）

## 迁移模型（一批数据 + 一个模型）

- 训练：170 条，留出：41 条（固定 ID，见 splits.json）
- 固定留出 MAE：**0.630 min**，ρ=0.919，≤1 min 80.5%
- 底座：keep340_best.pt（sha256 51f96cac1f06d400…）

## 两步法

- 可用变体：full, nocol, agnostic；选中：**agnostic**
  - full: MAE 0.838 ± 0.024 min（5 组 × 20 锚点）
  - nocol: MAE 0.767 ± 0.030 min（5 组 × 20 锚点）
  - agnostic: MAE 0.693 ± 0.032 min（5 组 × 20 锚点）

## 边界

- RT 为厂商文档峰顶、单针；不含重复进样/精密度。
- 结构来源：文档 SMILES 或 PubChem（CAS/名称），见 compounds.csv 的 structure_status。
- 不能把包内指标当作独立外部验证；换仪器/换梯度仍需锚点或重训。