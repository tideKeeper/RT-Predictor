# 配套示例（AG-0505）

本目录用内置方法包 **AG-0505 / Agilent 505** 演示两条完整工作流。所有文件均为 UTF-8（带 BOM，Excel 可直接打开），列名与程序要求一致。

> 示例只用于熟悉操作与核对结果，不代表新数据的预测精度。`reference/` 中的实测 RT 仅用于算误差，**不要**上传到目标表。

## 文件清单

```
examples/
├─ README.md
├─ A-transfer/                       # A. 迁移训练 + 迁移预测
│  ├─ 01_train_AG-0505.csv           # 433 行：id,smiles,rt_min
│  ├─ 02_splits_transfer.json        # 固定划分：train 348 / test 85
│  ├─ 03_targets_test_85.csv         # 85 行：id,smiles（无标签）
│  └─ reference/
│     └─ test_85_true_rt.csv         # 85 行实测 RT，仅用于核对
└─ B-twostep/                        # B. 两步法
   ├─ 01_anchors_seed1_20.csv        # 20 个锚点：id,smiles,rt_min
   ├─ 02_targets_413.csv             # 413 行目标：id,smiles
   └─ reference/
      └─ targets_413_true_rt.csv     # 413 行实测 RT，仅用于核对
```

## A. 迁移训练 + 迁移预测

### 操作步骤

1. 左侧进入 **迁移训练**。
2. 「训练 CSV/TSV」选择 `A-transfer/01_train_AG-0505.csv`。
3. 「splits.json（可选）」选择 `A-transfer/02_splits_transfer.json`。页面应显示训练 348 / 测试 85。
4. 点 **下一步：配置**。
   - 模型名称：`example-A`
   - 随机种子 seed：`1234`
   - 高级 → 迭代次数 iters：`800`
   - 严格模式：关闭
5. 点 **开始训练**，等待任务完成（CPU 参考约 7 秒）。
6. 训练结果卡会显示留出集（85 条）指标：
   - **MAE ≈ 0.8381 min**
   - 中位绝对误差 ≈ 0.5504 min
   - 误差 ≤ 0.5 min 占比 ≈ 48.2%
   - 误差 ≤ 1.0 min 占比 ≈ 69.4%
   - Spearman 秩相关 ≈ 0.853
7. 点结果卡上的 **去预测**（或左侧 **迁移预测**），选择刚训练的模型 `example-A__…`。
8. 「目标 CSV/TSV」选择 `A-transfer/03_targets_test_85.csv`；窗口余量保持关闭；点 **提交预测任务**。
9. 预测完成后导出 `predictions.csv`，与 `reference/test_85_true_rt.csv` 按 `id` 合并，可复算 MAE ≈ **0.8381 min**（85 条全部成功）。

> 训练结果页自动生成的「实测-预测散点 / 残差直方图」是**训练集自评估**，不是上面的留出集指标；两者不要混用。

## B. 两步法（锚点 + 目标）

### 操作步骤

1. 左侧进入 **两步法**。
2. 条件区填写或确认：
   - 色谱柱名：`Agilent ZORBAX Eclipse Plus C18`
   - 流动相 pH：`3.0`，pH 来源：`假设 assumed`
   - 死时间 t0：`0`
   - 粒径：`1.8 µm`
   - 模式：`自动 auto`；映射方式：`二次 quadratic`
3. 「锚点 CSV/TSV」选择 `B-twostep/01_anchors_seed1_20.csv`（20 个，RT 1.54–9.23 min，覆盖低/中/高区间）。
4. 「目标 CSV/TSV」选择 `B-twostep/02_targets_413.csv`（413 个非锚点化合物）。
5. 点 **提交两步法任务**，等待完成（CPU 参考约 2 秒）。
6. 结果应为：
   - 模式判定：`full`
   - 映射系数：`[1.2040916, 1.2320476, 2.2292218]`
   - 输出 433 行 = 20 个锚点 + 413 个目标
   - 非锚点 MAE ≈ **0.6506 min**
   - 25 个目标被标记为锚点 ROI 范围外（外推，谨慎使用）
   - 警告：`W_PH_INFERRED`（pH 为假设值）、`W_ANCHOR_OUTLIER`（5 个锚点残差偏大）、`W_OUT_OF_RANGE`

### 核对 MAE

导出 `predictions.csv` 后与 `reference/targets_413_true_rt.csv` 按 `id` 合并，只取：

- `status == ok`
- `is_anchor == False`
- 实测 `rt_min` 非空

再计算 `abs(rt_pred_min - rt_min)` 的均值，应得到 ≈ **0.650612 min**。锚点行也出现在输出里，但计算精度时必须排除。

## 也可以不用这些文件

程序首页和两个功能页都有 **「载入 AG-0505 示例」** 按钮，效果与本目录一致：自动完成上传、划分与条件填充。本目录适合离线分发、批量核对和写报告时引用固定输入。

## 常见差异

- **数值最后几位不同**：CPU 线程数、PyTorch 版本可能导致极小的浮点差异；MAE 应在 0.8381 / 0.6506 附近。
- **训练时间更长**：首次运行需加载 torch/模型；老机器或杀毒软件扫描时会明显变慢。
- **两步法结果里出现锚点**：这是设计行为，锚点用于拟合绝对 RT，也会一并输出并标记 `is_anchor=True`。
- **目标表多了 `rt_min` 列**：上传目标表时请删掉标签列，只保留 `id,smiles`；带标签不会提升预测，反而容易误用。
