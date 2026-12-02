# RT-Predictor 收束包

面向液相色谱保留时间（RT）预测的可复现工程包：**训练底座 + 可运行应用 + 公开测试数据**。内容按 2026-12-02 的最新成果收束，只保留一条主线，不混放历史版本、中间产物和重复文档。

> 应用版本：**v0.2.0**（2026-11-30 发布）　｜　收束日期：2026-12-02

---

## 1. 目录

| 目录 | 内容 | 入口 |
| --- | --- | --- |
| [`for train/`](<for train/README.md>) | 训练底座：GNN-RT 上游原版、2-step 官方代码、PyTorch 复刻训练脚本 | `for train/README.md` |
| [`application/`](application/README.md) | Web 应用 v0.2.0 的说明、示例与模型；免安装包在 Release | [Releases · v0.2.0](https://github.com/tideKeeper/RT-Predictor/releases/tag/v0.2.0) |
| [`for test/`](<for test/README.md>) | 三套公开数据，覆盖迁移训练、两步法、跨方法盲测 | `for test/README.md` |
| [`docs/`](<docs/RT-predict指引.html>) | 原理与选路指引、实验室验证摘要 | `docs/RT-predict指引.html` |

```text
RT-Predictor/
├─ README.md                         # 本文件
├─ THIRD_PARTY_NOTICES.md            # 第三方组件与许可汇总
├─ application/
│  ├─ README.md
│  └─ RT-Predictor-Web-v0.2.0/       # 完整发布包，双击 exe 即用
├─ for train/
│  ├─ README.md
│  ├─ upstream/
│  │  ├─ GNN-RT/                     # 上游原版（TensorFlow 1.x，AGPL-3.0）
│  │  └─ 2-step/                     # 两步法官方代码（AGPL-3.0）
│  └─ pytorch/                       # 可跑的 PyTorch 复刻底座
│     ├─ common.py  dataset.py  model.py  train.py  evaluate.py
│     ├─ configs/                    # 训练参数快照（只作对照）
│     └─ weights/                    # full / keep340 两个底座权重
├─ for test/
│  ├─ README.md
│  ├─ A-transfer_AG0505/
│  ├─ B-twostep_AG0505/
│  └─ C-twostep_AG0325/
└─ docs/
   ├─ RT-predict指引.html            # 原理、效果与选路
   └─ 实验室验证_摘要.md              # 实验室验证的聚合指标
```

---

## 2. 结果一览

| 场景 | 数据 / 规模 | 结果 |
| --- | --- | --- |
| GNN 底座，SMRT 留出集 | 70,182 训练 / 7,798 留出（full 口径，总 77,980） | MAE **39.12 s**，R² **0.8558** |
| 迁移训练，AG-0505 | 348 训练 / 85 测试 | MAE **0.8381 min**，中位 0.5504 min，Spearman 0.853 |
| 两步法，AG-0505 | 20 锚点 / 413 目标 | MAE **0.6506 min**（full 模式） |
| 两步法，AG-0325（跨方法） | 20 锚点 / 212 目标 | MAE **1.1237 min**（agnostic 模式） |
| 实验室验证：36 种兽药 | 10 折交叉验证 | 迁移 MAE **0.836 min**；两步法 agnostic **0.751 min** |
| 实验室验证：33 种农药 | 20 锚点 / 13 目标 | 两步法 agnostic MAE **0.454 min**，中位 0.206 min，≤0.5 min 占 **69.2%** |

> 前四行可用本包复现；最后两行是实验室实测的聚合结果。详见 [`docs/实验室验证_摘要.md`](docs/实验室验证_摘要.md)。

---

## 3. 快速开始

### 3.1 直接用应用

Windows 免安装包不进 Git 仓库：运行时里的 `torch_cpu.dll` 约 238MB，超过 GitHub 单文件 100MB 限制。从 [Releases · v0.2.0](https://github.com/tideKeeper/RT-Predictor/releases/tag/v0.2.0) 下载 `RT-Predictor-Web-v0.2.0.zip`，解压后：

1. 双击 **`RT-Predictor.exe`**。
2. 程序在托盘常驻，通常 5–20 秒后自动打开 `http://127.0.0.1:8765/`。
3. 首页「自检」确认 4 个内置模型均为 OK；可直接载入 AG-0505 演示数据。
4. 退出：右键托盘图标 → **退出**；不要只关浏览器。

完整操作见 [`application/RT-Predictor-Web-v0.2.0/README.md`](application/RT-Predictor-Web-v0.2.0/README.md)。

### 3.2 用 `for test/` 复现公开指标

- **A 迁移**：训练表 + 固定 splits + 85 条目标，预期 MAE ≈ 0.8381 min。
- **B 两步法**：20 锚点 + 413 目标，预期 MAE ≈ 0.6506 min。
- **C 跨方法**：20 锚点 + 212 目标，预期 MAE ≈ 1.1237 min（agnostic）。

每套数据的文件格式、上传步骤、条件和预期指标见 [`for test/README.md`](<for test/README.md>)。

### 3.3 从上游数据训练底座

```bash
cd "for train/pytorch"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1) 由上游 SMRT 数据生成缓存（约 220 MB，首次需要几分钟）
python dataset.py

# 2) 训练 full 底座（CPU 可跑，150 轮耗时取决于核数）
python train.py --tag full

# 3) 在 SMRT 留出集上评估
python evaluate.py --tag full
```

数据来源、keep340 口径、上游 TensorFlow 原版与 2-step 官方训练流程见 [`for train/README.md`](<for train/README.md>)。

---

## 4. 数据与许可

- **公开数据**：`for test/` 与应用内置方法包来自 Agilent 505 / Agilent 325 等公开方法数据；GNN 底座使用 GNN-RT 公开的 SMRT 数据集。
- **上游许可**：GNN-RT 与 2-step 代码均为 **AGPL-3.0**，详见各自目录的 `LICENSE`。应用还包含 RDKit、PyTorch、RepoRT 等组件，权威清单见 [`application/RT-Predictor-Web-v0.2.0/THIRD_PARTY_NOTICES.md`](application/RT-Predictor-Web-v0.2.0/THIRD_PARTY_NOTICES.md)。
- **分发提醒**：`application/` 约 693 MB，若上传 GitHub 需使用 Git LFS；对外再分发前请逐项确认模型权重与第三方组件的许可。

---

## 5. 文档

- [RT-predict 指引](<docs/RT-predict指引.html>)：GNN 底座 → 迁移学习 → 两步法的原理、效果与方法选路。
- [实验室验证摘要](docs/实验室验证_摘要.md)：实验室实测的聚合指标与适用场景。
- [训练底座说明](<for train/README.md>) ｜ [PyTorch 复刻说明](<for train/pytorch/README.md>) ｜ [测试数据说明](<for test/README.md>)
- [第三方组件与许可](THIRD_PARTY_NOTICES.md)
