# 第三方组件与许可

本包包含或依赖以下第三方工作。**权威清单以应用内 [`THIRD_PARTY_NOTICES.md`](application/RT-Predictor-Web-v0.2.0/THIRD_PARTY_NOTICES.md) 为准**；本文件只做汇总，方便在训练底座与数据层面快速定位。

> 对外再分发（包括把应用放到公网、把权重/代码并入其他产品）前，请逐项确认许可与署名要求。上游 GNN-RT、2-step 均为 **AGPL-3.0**，是最需要先确认的两项。

---

## 1. 训练底座

| 组件 | 用途 | 许可 / 来源 |
| --- | --- | --- |
| **GNN-RT** | GNN 保留时间底座、SMRT 数据、论文方法 | **AGPL-3.0**；<https://github.com/Qiong-Yang/GNN-RT>；Yang et al., *Anal. Chem.* 2021 |
| **2-step** | 两步法模型、官方代码与三个变体权重 | **AGPL-3.0**；<https://github.com/boecker-lab/2-step>；应用内标注为 Kretschmer 等, *Nat. Methods* 2026 |

- `for train/upstream/GNN-RT/LICENSE`、`for train/upstream/2-step/LICENSE` 为上游原始许可文本，未修改。
- `for train/pytorch/` 是对 GNN-RT 结构的 PyTorch 复刻；`for train/pytorch/weights/` 的权重随该工作派生。再分发时请同时保留上游署名与 AGPL 文本。
- 2-step 的三个变体权重已随应用放在 `models/twostep/`，官方推理代码在 `third_party/twostep/`；训练代码在 `for train/upstream/2-step/`。

---

## 2. 应用运行时与数据

| 组件 | 用途 | 许可（以各自仓库为准） |
| --- | --- | --- |
| **RepoRT** | HSM / Tanaka 色谱柱参数表（`data/RepoRT/`） | 见应用内 notices 与原始数据说明 |
| **RDKit** | 分子解析、指纹 | BSD 3-Clause |
| **PyTorch** | 模型推理/训练 | BSD-style |
| **NumPy / pandas / SciPy / scikit-learn** | 数值、表格、统计 | BSD 3-Clause |
| **chemprop** | 两步法相关组件 | 见应用内 notices / 上游仓库 |
| **FastAPI / Uvicorn / Pydantic / openpyxl** | 本地 Web 服务与 Excel 导出 | MIT / BSD / MIT / MIT |
| **Vue 3 / Element Plus / ECharts / Pinia / vue-router / axios** | 前端 | MIT / MIT / Apache-2.0 / MIT / MIT / MIT |

上表的许可为常见发行许可，具体版本与条款以各项目仓库、应用内 `THIRD_PARTY_NOTICES.md` 以及随包许可文件为准；如果某组件未在本包内附许可文本，请从其官方仓库获取。

---

## 3. 数据

| 数据 | 来源 | 说明 |
| --- | --- | --- |
| SMRT 数据集 | GNN-RT 公开仓库 | `for train/upstream/GNN-RT/data/`，随上游仓库分发；使用条款以上游为准 |
| AG-0043 / AG-0078 / AG-0325 / AG-0505 | Agilent 公开方法数据 | 应用 `data/packages/`；`for test/` 的 A/B/C 取自 AG-0505 / AG-0325 |
| SX-0332 | SCIEX 公开方法数据 | 应用 `data/packages/` |

公开方法数据的原始使用条款请遵循 Agilent / SCIEX 或原始数据提供方；本包只做格式整理与示例拆分。

---

## 4. AGPL 提醒

GNN-RT 与 2-step 使用 **AGPL-3.0**。如果你：

- 修改并分发这两份代码；
- 把它们的代码/权重并入对外提供的软件；
- 通过网络向外部用户提供基于它们的服务；

需要按 AGPL 的要求提供相应源码并保留许可与署名。应用自带的 `THIRD_PARTY_NOTICES.md` 已列明各组件的许可与使用条件；对外发布前请按实际分发方式确认合规结论。
