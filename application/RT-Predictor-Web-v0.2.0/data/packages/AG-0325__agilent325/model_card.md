# 模型卡：AG-0325（agilent325）

- 方法：《325. 使用 Agilent 1260 Infinity II Prime LC 系统与 Agilent Ultivo 三重四极杆 LC/MS 进行农药的多方法分析》
- 品牌 / 环境等级：Agilent / E3
- 化合物：232 条，RT 1.71–19.02 min
- 数据剔除：源文档 RT 行 254 → 唯一结构 233 → 入包 232（明细见 exclusions.csv）
- 环境：柱 Agilent InfinityLab Poroshell 120 EC-C18；pH 3.0 （inferred，inferred: 甲酸铵+甲酸缓冲）

## 迁移模型（一批数据 + 一个模型）

- 训练：187 条，留出：45 条（固定 ID，见 splits.json）
- 固定留出 MAE：**1.708 min**，ρ=0.879，≤1 min 35.6%
- 底座：keep340_best.pt（sha256 51f96cac1f06d400…）

## 两步法

- 可用变体：full, nocol, agnostic；选中：**agnostic**
  - full: MAE 1.336 ± 0.162 min（5 组 × 20 锚点）
  - nocol: MAE 1.253 ± 0.171 min（5 组 × 20 锚点）
  - agnostic: MAE 1.166 ± 0.112 min（5 组 × 20 锚点）

## 边界

- RT 为厂商文档峰顶、单针；不含重复进样/精密度。
- 结构来源：文档 SMILES 或 PubChem（CAS/名称），见 compounds.csv 的 structure_status。
- 不能把包内指标当作独立外部验证；换仪器/换梯度仍需锚点或重训。