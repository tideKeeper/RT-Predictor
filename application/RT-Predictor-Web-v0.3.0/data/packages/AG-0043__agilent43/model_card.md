# 模型卡：AG-0043（agilent43）

- 方法：《43. Development of a Method for Multipesticide Analysis Using the Agilent 1260 Infinity Analytical SFC System with Triple Quadrupole MS Detection》
- 品牌 / 环境等级：Agilent / E0
- 化合物：221 条，RT 1.56–17.86 min
- 数据剔除：源文档 RT 行 223 → 唯一结构 221 → 入包 221（明细见 exclusions.csv）
- 环境：柱 未匹配；pH None （none，None）

## 迁移模型（一批数据 + 一个模型）

- 训练：176 条，留出：45 条（固定 ID，见 splits.json）
- 固定留出 MAE：**2.208 min**，ρ=0.474，≤1 min 33.3%
- 底座：keep340_best.pt（sha256 51f96cac1f06d400…）

## 两步法

- 可用变体：agnostic；选中：**agnostic**
  - agnostic: MAE 2.583 ± 0.042 min（5 组 × 20 锚点）

## 边界

- RT 为厂商文档峰顶、单针；不含重复进样/精密度。
- 结构来源：文档 SMILES 或 PubChem（CAS/名称），见 compounds.csv 的 structure_status。
- 不能把包内指标当作独立外部验证；换仪器/换梯度仍需锚点或重训。