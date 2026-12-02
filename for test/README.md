# for test · 可以尝试的公开数据

三套数据都来自**公开的 Agilent 方法包**，覆盖迁移训练、两步法和跨方法盲测。可以直接在 `application/` 的 Web 界面里上传，也可以用来核对导出结果。

| 目录 | 任务 | 输入 | 目标 | 参考指标 |
| --- | --- | --- | --- | --- |
| `A-transfer_AG0505/` | 迁移训练 + 迁移预测 | 433 行训练表 + 固定 splits（348 / 85） | 85 行 `id,smiles` | MAE ≈ **0.8381 min** |
| `B-twostep_AG0505/` | 两步法 | 20 个锚点（RT 1.54–9.23）+ 413 个目标 | 413 行 `id,smiles` | MAE ≈ **0.6506 min**（full） |
| `C-twostep_AG0325/` | 两步法，跨方法盲测 | 20 个锚点（RT 3.321–19.016）+ 212 个目标 | 212 行 `id,smiles` | MAE ≈ **1.1237 min**（agnostic） |

> 所有 CSV 都是 UTF-8（带 BOM），Excel 可直接打开。列名必须保持 `id,smiles,rt_min`（训练/锚点）或 `id,smiles`（目标）。
>
> `reference/` 里是实测 RT，**只用于算误差，不要上传到目标表**。目标表多一列 `rt_min` 不会提升预测，只会让结果无法核对。

---

## A. 迁移训练（AG-0505）

### 文件

```text
A-transfer_AG0505/
├─ 01_train_433.csv                    # 433 行：id,smiles,rt_min
├─ 02_splits_train348_test85.json      # 固定划分：train 348 / test 85
├─ 03_targets_test85.csv               # 85 行：id,smiles（无标签）
└─ reference/
   └─ test85_truth.csv                 # 85 行实测 RT，仅核对
```

### 步骤

1. 左侧 **迁移训练** → 训练 CSV 选 `01_train_433.csv`。
2. splits.json 选 `02_splits_train348_test85.json`，页面应显示 **训练 348 / 测试 85**。
3. 配置：模型名 `example-A`，seed `1234`，迭代次数 `800`，严格模式关闭。
4. 开始训练（CPU 约几秒）。结果卡应显示留出集 85 条：
   - MAE ≈ **0.8381 min**
   - 中位绝对误差 ≈ **0.5504 min**
   - ≤ 0.5 min ≈ **48.2%**
   - ≤ 1.0 min ≈ **69.4%**
   - Spearman ≈ **0.853**
5. 点 **去预测** → 目标 CSV 选 `03_targets_test85.csv` → 提交。
6. 导出 `predictions.csv`，与 `reference/test85_truth.csv` 按 `id` 合并，85 条全部成功时 MAE 应回到 ≈ **0.8381 min**。

> 训练结果页的“实测-预测散点 / 残差直方图”是**训练集自评估**，不是上面的 85 条留出指标，两者不要混用。

---

## B. 两步法（AG-0505）

### 文件

```text
B-twostep_AG0505/
├─ 01_anchors_seed1_20.csv             # 20 个锚点：id,smiles,rt_min
├─ 02_targets_413.csv                  # 413 行目标：id,smiles
└─ reference/
   └─ targets413_truth.csv             # 413 行实测 RT，仅核对
```

### 条件与步骤

1. 左侧 **两步法**，条件填：
   - 色谱柱：`Agilent ZORBAX Eclipse Plus C18`
   - 流动相 pH：`3.0`，pH 来源：`假设 assumed`
   - 死时间 t0：`0`
   - 粒径：`1.8 µm`
   - 模式：`自动 auto`；映射：`二次 quadratic`
2. 锚点 CSV 选 `01_anchors_seed1_20.csv`（20 个，覆盖低/中/高 RT）。
3. 目标 CSV 选 `02_targets_413.csv`（413 个非锚点）。
4. 提交，CPU 约 2 秒。结果应为：
   - 模式判定 **full**
   - 映射系数 **`[1.2040916, 1.2320476, 2.2292218]`**
   - 输出 433 行 = 20 锚点 + 413 目标
   - 非锚点 MAE ≈ **0.6506 min**
   - 25 个目标在锚点 ROI 范围外（外推，谨慎使用）
   - 警告：`W_PH_INFERRED`、`W_ANCHOR_OUTLIER`（5 个锚点残差偏大）、`W_OUT_OF_RANGE`

### 核对

导出 `predictions.csv`，与 `reference/targets413_truth.csv` 按 `id` 合并，只取：

- `status == "ok"`
- `is_anchor == False`
- 实测 `rt_min` 非空

再算 `abs(rt_pred_min - rt_min)` 的均值，应得到 ≈ **0.650612 min**。锚点行也在输出里，但算精度时必须排除。

---

## C. 跨方法两步法（AG-0325）

### 文件

```text
C-twostep_AG0325/
├─ 01_anchors_seed1_20.csv             # 20 个锚点：id,smiles,rt_min（RT 3.321–19.016）
├─ 02_targets_212.csv                  # 212 行目标：id,smiles（RT 1.714–18.581）
└─ reference/
   └─ targets212_truth.csv             # 212 行实测 RT，仅核对
```

### 步骤

1. 左侧 **两步法**。
2. **条件区全部留空**（柱名、pH、t0、粒径都不填），模式保持 `自动 auto`，映射 `二次 quadratic`。
3. 锚点 CSV 选 `01_anchors_seed1_20.csv`；目标 CSV 选 `02_targets_212.csv`。
4. 提交。程序会因为没有 pH / 柱信息降为 **agnostic**，并给出 `W_MODE_DOWNGRADED` 与 `W_T0_DEFAULT`。
5. 预期：非锚点 212 条，MAE ≈ **1.1237 min**，中位绝对误差 ≈ **0.8020 min**。
6. 结果还会带 `W_ANCHOR_OUTLIER`（2 个锚点残差偏大）与 `W_OUT_OF_RANGE`（23 个目标在锚点 ROI 外）；与 B 一样，这两项不阻断预测。

### 说明

- AG-0325 是另一根柱子（Agilent InfinityLab Poroshell 120 EC-C18，1.9 µm），RT 范围比 AG-0505 宽，误差更大是正常的；这套数据用来观察**跨方法**还能不能保持排序和量级，不是拿来做“最好成绩”的。
- 不要为了追求更小 MAE 去填 `Poroshell 120 EC-C18 + pH 3.0 + full`：同一划分下 full 的 MAE 是 **1.5430 min**，反而更差。C 的默认口径就是 **agnostic**。
- 锚点只覆盖 20 个化合物，目标里 1.7–3.3 min 的早期峰没有锚点托底，误差会集中在那里。

---

## 复算指标的小脚本

把应用导出的 `predictions.csv` 和对应 `reference/*.csv` 放在同一目录，按需改文件名：

```python
import pandas as pd

pred = pd.read_csv("predictions.csv")
truth = pd.read_csv("reference/targets413_truth.csv")
truth = truth.rename(columns={"rt_min": "rt_true"})

m = pred.merge(truth[["id", "rt_true"]], on="id")
m = m[(m["status"] == "ok") & (~m["is_anchor"]) & m["rt_true"].notna()]
mae = (m["rt_pred_min"] - m["rt_true"]).abs().mean()
print(len(m), round(mae, 6))
```

不同版本的列名可能略有差异，以导出文件的实际表头为准。

---

## 常见问题

- **数值最后几位不同**：CPU 线程数、PyTorch 版本会造成极小浮点差异；MAE 在 0.8381 / 0.6506 / 1.1237 附近即正常。
- **两步法输出里有锚点**：这是设计行为，锚点用于拟合绝对 RT，也会一并输出并标 `is_anchor=True`；算 MAE 时排除。
- **目标表带了 `rt_min`**：删掉，只留 `id,smiles`；带标签不会提升预测。
- **上传后提示列名不对**：检查表头是否为 `id,smiles`（目标）或 `id,smiles,rt_min`（训练/锚点），不要用中文列名。
- **想用自己的数据**：按同样格式准备即可，不需要改代码；锚点要尽量覆盖目标 RT 范围，否则外推会明显变差。

---

## 数据来源

- A/B 来自应用内置的 **AG-0505 / Agilent 505** 公开方法包；C 来自 **AG-0325 / Agilent 325** 公开方法包。
- 方法数据的原始使用条款请遵循 Agilent / 原始数据提供方；应用与上游代码的许可见根目录 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。
