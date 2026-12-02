# for train · 训练底座

本目录回答一个问题：**这些 RT 预测模型是怎么训出来的，能不能从公开数据重跑一遍。**

只保留三块内容：

```text
for train/
├─ upstream/
│  ├─ GNN-RT/          # GitHub 上游原版：TensorFlow 1.x + SMRT 数据（AGPL-3.0）
│  └─ 2-step/          # GitHub 上游原版：两步法官方代码（AGPL-3.0）
└─ pytorch/            # 本项目实际使用的 PyTorch 复刻：可跑、可评估、权重兼容
```

> 上游 GNN-RT 是 2021 年的 TensorFlow 1.x 代码，直接在新环境里装不起来；应用里的底座权重是 PyTorch 格式。因此本包把**上游原版完整保留作依据**，另给一份**逐层对齐的 PyTorch 复刻**用于实际训练和复现。两者不是重复文件，职责不同。

---

## 1. 快速开始（PyTorch 复刻）

要求：64 位 Python 3.10+，能安装 PyTorch；CPU 即可，有 CUDA 会自动用。

```bash
cd "for train/pytorch"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1) 从上游 SMRT 数据生成缓存：约 220 MB，首次几分钟
python dataset.py

# 2) 训练 full 底座（150 轮；CPU 耗时取决于核数）
python train.py --tag full

# 3) 在 SMRT 留出集上评估，产出指标、预测表和误差图
python evaluate.py --tag full
```

跑完后：

```text
pytorch/
├─ data/cache/smrt_r1_full.pkl        # 生成物，约 219.6 MB，不要提交
└─ results/full/
   ├─ best.pt  last.pt                # 最优 / 最后一轮权重
   ├─ history.json  run_config.json
   ├─ metrics.json  pred_test.csv  evaluation.png   # evaluate.py 产物
```

想先确认环境是否通，用 300 条做冒烟（结果没有意义，只验证管线）：

```bash
python dataset.py --limit 300
python train.py --pkl data/cache/smrt_r1_n300.pkl --limit 300 --epochs 2 --tag smoke
python evaluate.py --tag smoke --pkl data/cache/smrt_r1_n300.pkl
```

---

## 2. 数据与口径

### 2.1 来源

上游 `GNN-RT/data/` 自带：

| 文件 | 内容 |
| --- | --- |
| `SMRT_dataset.csv` | SMRT 全量，12.6 MB |
| `SMRT_train_set.txt` | 训练用 SMILES + RT（秒） |
| `SMRT_test_set.txt` | 留出用 SMILES + RT（秒） |

`pytorch/dataset.py` 默认读取 `../upstream/GNN-RT/data/`，不需要手工改路径；换数据目录时加 `--data-dir`。

### 2.2 两个底座口径

| 口径 | 处理 | 规模 | embedding N | 参数量 | 留出 MAE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| **full** | 删除 RT < 340 s 的死体积峰 | 77,980 → 70,182 训练 / 7,798 留出 | 477 | 51,169 | **39.12 s** | **0.8558** |
| **keep340** | 保留死体积峰，删除解析失败/重复/同组冲突 | 79,930 → 71,937 训练 / 7,993 留出 | 487 | 51,649 | 48.07 s | 0.8288 |

- `train.py` 再从训练集里切 10% 做 dev：full 为 63,164 / 7,018，keep340 为 64,744 / 7,193。
- **本包只提供 full 的完整清洗与缓存生成**。本包未附 keep340 的精确清洗脚本，`dataset.py` 不伪造这条路径；`weights/keep340_best.pt` 仍然保留，因为应用里的迁移底座用的就是它。
- 两个缓存需要现场生成（full 219.6 MB、keep340 224.9 MB），或自行复现。

### 2.3 full 的训练设置

```text
epochs 150 · batch 32 · lr 1e-4 · lr ×0.85 / 10 epochs
dev_frac 0.10 · patience 30 · seed 1234
```

参考轨迹：最优第 **141** 轮，dev MAE **38.378 s**；留出集 MAE **39.12 s**、RMSE **66.29 s**、R² **0.8558**、中位 AE **23.77 s**、30 s 内 **58.8%**、60 s 内 **83.0%**。

keep340 参考：最优第 150 轮仍在下降（150 轮不够），dev **47.066 s**；留出 MAE **48.07 s**、R² 0.8288；低 RT 段（< 600 s）MAE **100.48 s** 是主要误差来源。它的价值在迁移表示更好：保留低 RT 段信息后，冻结底座、只训回归头即可适配新方法，适合小样本迁移。

> `configs/` 里的 JSON 是上述两次训练的**参数快照**，供对照和写报告引用；`train.py` 不读取 `--config`，请直接用命令行参数。

---

## 3. 上游原版怎么用

### 3.1 GNN-RT（TensorFlow 1.x）

`upstream/GNN-RT/` 是 GitHub 原版，保留 `preprocess.py`、`train.py`、`Transferlearning.py`、`LICENSE` 和 SMRT 数据。它是论文结果与数据划分的出处，但依赖 TensorFlow 1.x / 旧版 RDKit，**不建议在新环境直接跑**；要复现训练请用上面的 `pytorch/`。

- 上游：<https://github.com/Qiong-Yang/GNN-RT>
- 许可：**AGPL-3.0**（见 `upstream/GNN-RT/LICENSE`）
- 论文：Yang et al., *Analytical Chemistry*, 2021

### 3.2 2-step（两步法官方代码）

`upstream/2-step/` 是 Boecker lab 的官方仓库，含 `train.py`、`predict.py`、`evaluate.py`、`benchmark_splits/` 和 `LICENSE`。正常预测不需要重训两步法：应用已经内置官方推理代码与三个变体权重（full / nocol / agnostic），放在 `application/.../third_party/twostep/` 与 `models/twostep/`。

要从零训练两步法，按 `upstream/2-step/README.md` 建环境（`env.yaml` / `env_cuda.yaml`）并准备其 benchmark 数据；这部分不在本包的日常使用路径上。

- 上游：<https://github.com/boecker-lab/2-step>
- 许可：**AGPL-3.0**（见 `upstream/2-step/LICENSE`）

---

## 4. 目录内还有哪些文件

| 路径 | 作用 |
| --- | --- |
| `pytorch/common.py` | GNN-RT 数据管线：SMILES → WL 指纹 / 邻接矩阵，`make_batch` |
| `pytorch/dataset.py` | 读上游 SMRT 数据、清洗、切分、写缓存 pkl |
| `pytorch/model.py` | 与上游逐层对齐的 PyTorch 模型（6 层 GNN + 6 层 MLP，dim 48） |
| `pytorch/train.py` | 训练循环、早停、学习率衰减、保存 best/last |
| `pytorch/evaluate.py` | MAE/RMSE/R²、分箱、最差分子、外推检查、误差图 |
| `pytorch/requirements.txt` | 实测环境的最小依赖 |
| `pytorch/weights/` | `full_best.pt`、`keep340_best.pt` 及 SHA256 说明 |
| `pytorch/configs/` | full / keep340 / small 三次训练的参数快照 |
| `pytorch/LICENSE` | AGPL-3.0 全文（PyTorch 复刻随 GNN-RT 许可） |

更细的脚本说明见 [`pytorch/README.md`](pytorch/README.md)，权重校验见 [`pytorch/weights/README.md`](pytorch/weights/README.md)。

---

## 5. 许可与数据来源

- 上游两份代码均为 **AGPL-3.0**。修改、分发或通过网络提供服务时，请遵守 AGPL 的源码开放要求；不要把上游 `LICENSE` 删掉。
- SMRT 数据来自 GNN-RT 公开仓库；Agilent / SCIEX 方法数据的使用请遵循原始数据条款。
