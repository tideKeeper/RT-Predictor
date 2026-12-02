# 模型卡：AG-0078（agilent78）

- 方法：《78. 使用超高灵敏度三重四极杆质谱仪实现水中药物和个人护理用品 (PPCP) 的高通量检测》
- 品牌 / 环境等级：Agilent / E3
- 化合物：355 条，RT 0.62–13.08 min
- 数据剔除：源文档 RT 行 379 → 唯一结构 357 → 入包 355（明细见 exclusions.csv）
- 环境：柱 Agilent ZORBAX Eclipse Plus C18；pH 4.7 （inferred，inferred: 乙酸铵+乙酸缓冲）

## 迁移模型（一批数据 + 一个模型）

- 训练：285 条，留出：70 条（固定 ID，见 splits.json）
- 固定留出 MAE：**0.794 min**，ρ=0.806，≤1 min 70.0%
- 底座：keep340_best.pt（sha256 51f96cac1f06d400…）

## 两步法

- 可用变体：full, nocol, agnostic；选中：**agnostic**
  - full: MAE 0.950 ± 0.069 min（5 组 × 20 锚点）
  - nocol: MAE 1.041 ± 0.038 min（5 组 × 20 锚点）
  - agnostic: MAE 0.848 ± 0.032 min（5 组 × 20 锚点）

## 边界

- RT 为厂商文档峰顶、单针；不含重复进样/精密度。
- 结构来源：文档 SMILES 或 PubChem（CAS/名称），见 compounds.csv 的 structure_status。
- 不能把包内指标当作独立外部验证；换仪器/换梯度仍需锚点或重训。