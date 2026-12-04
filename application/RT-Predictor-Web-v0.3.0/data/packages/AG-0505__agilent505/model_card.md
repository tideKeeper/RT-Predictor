# 模型卡：AG-0505（agilent505）

- 方法：《505. Improved LC/MS/MS Pesticide Multiresidue Analysis Using Triggered MRM and Online Dilution》
- 品牌 / 环境等级：Agilent / E3
- 化合物：433 条，RT 1.41–9.62 min
- 数据剔除：源文档 RT 行 466 → 唯一结构 436 → 入包 433（明细见 exclusions.csv）
- 环境：柱 Agilent ZORBAX Eclipse Plus C18；pH 3.0 （inferred，inferred: 甲酸铵+甲酸缓冲）

## 迁移模型（一批数据 + 一个模型）

- 训练：348 条，留出：85 条（固定 ID，见 splits.json）
- 固定留出 MAE：**0.838 min**，ρ=0.852，≤1 min 69.4%
- 底座：keep340_best.pt（sha256 51f96cac1f06d400…）

## 两步法

- 可用变体：full, nocol, agnostic；选中：**nocol**
  - full: MAE 0.673 ± 0.036 min（5 组 × 20 锚点）
  - nocol: MAE 0.620 ± 0.042 min（5 组 × 20 锚点）
  - agnostic: MAE 0.627 ± 0.033 min（5 组 × 20 锚点）

## 边界

- RT 为厂商文档峰顶、单针；不含重复进样/精密度。
- 结构来源：文档 SMILES 或 PubChem（CAS/名称），见 compounds.csv 的 structure_status。
- 不能把包内指标当作独立外部验证；换仪器/换梯度仍需锚点或重训。