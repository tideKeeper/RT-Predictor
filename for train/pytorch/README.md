# for train/pytorch · PyTorch 复刻底座

GNN-RT 的 PyTorch 实现，结构与上游 TensorFlow 版逐层对应；应用里的 `full_best.pt` / `keep340_best.pt` 就是这套代码训练/兼容的格式。目标不是改写论文，而是让训练、评估、迁移在普通 CPU 环境里可跑、可核对。

---

## 1. 文件

| 文件 | 作用 |
| --- | --- |
| `common.py` | 数据管线：读 SMILES、RDKit 解析、WL 指纹、块对角邻接矩阵、词表、`make_batch` |
| `dataset.py` | 读上游 SMRT 文本 → 清洗/切分 → 写 `data/cache/smrt_r1_*.pkl` |
| `model.py` | `Model`：`embed(N,48)` → 6 层消息传递 → 按原子数求和 → 6 层 MLP → 1 个 RT |
| `train.py` | 训练循环、90/10 dev、早停、学习率衰减、保存 best/last |
| `evaluate.py` | 留出集 MAE/RMSE/R²、分箱、最差分子、外推检查、误差图 |
| `configs/` | full / keep340 / small 三次训练的参数快照（供对照，不被代码读取） |
| `weights/` | `full_best.pt`、`keep340_best.pt` 与 SHA256 说明 |
| `LICENSE` | AGPL-3.0 全文；本目录是 GNN-RT 的 PyTorch 复刻，按 AGPL-3.0 分发 |

模型要点：

```text
DIM = 48, LAYER_GNN = 6, LAYER_MLP = 6
encode:  h = embed(fps)
         for 6 层: msg = relu(W_gnn[l](h)); h = normalize(msg + adj @ msg)
         z = 按分子原子数 sum 池化
head:    6 层 relu(W_mlp) → Linear(48, 1)
```

`model.py` 只有模型类，不依赖 `repo/`、`networkx` 或任何对账文件；迁移学习时冻结的就是 `encode`，只重训 `head`。

---

## 2. 数据流

```text
for train/upstream/GNN-RT/data/
├─ SMRT_train_set.txt   ─┐
└─ SMRT_test_set.txt    ─┤
                          ▼
                    dataset.py
                    ├─ RDKit 解析、丢掉含 '.' 的混合物
                    ├─ 只在训练集上建词表；测试集复用，未见指纹 → UNK
                    ├─ 特征化：WL 指纹 id + 邻接矩阵 + 原子数
                    └─ data/cache/smrt_r1_full.pkl
                          │  {"train": [...], "test": [...], "vocab": {...}, "N": 477, "radius": 1}
                          ▼
                    train.py（训练集再切 10% dev）
                    └─ results/<tag>/best.pt
                          ▼
                    evaluate.py
                    └─ results/<tag>/metrics.json、pred_test.csv、evaluation.png
```

- 缓存文件名：全量 `smrt_r1_full.pkl`；`--limit N` 时为 `smrt_r1_nN.pkl`（`N` 是原始行数，清洗后可能更少）。
- 全量缓存约 **219.6 MB**，`keep340` 约 **224.9 MB**；都不随包提供。
- `dataset.py` 只复现 **full** 口径（删 RT < 340 s 的死体积峰）。**本包未附 keep340 的精确清洗脚本**，所以本脚本不生成 keep340 缓存；`weights/keep340_best.pt` 仍可用于应用内迁移，但要复算它的留出集指标，需要你自己复现 keep340 缓存。

---

## 3. 命令

### 3.1 全量

```bash
python dataset.py
python train.py --tag full
python evaluate.py --tag full
```

默认参数与参考配置一致：150 轮、batch 32、lr 1e-4、每 10 轮 ×0.85、dev 10%、patience 30、seed 1234。

### 3.2 小样本冒烟

```bash
python dataset.py --limit 300
python train.py --pkl data/cache/smrt_r1_n300.pkl --limit 300 --epochs 2 --tag smoke
python evaluate.py --tag smoke --pkl data/cache/smrt_r1_n300.pkl
```

300 条样本（词表 `N=200`）只够跑通链路，2 轮必然欠拟合（dev MAE 会远高于基线，预测接近常数）。这组命令只用来确认**路径、导入、缓存、训练、评估**整条链路是通的，不要引用它的指标。

### 3.3 换数据目录

```bash
python dataset.py --data-dir "D:\path\to\smrt\text"
```

目录内必须有 `SMRT_train_set.txt` 和 `SMRT_test_set.txt`；没有测试集时加 `--no-test`。

### 3.4 常用参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--pkl` | `data/cache/smrt_r1_full.pkl` | 训练/评估用的缓存 |
| `--limit` | 0（全量） | 只用前 N 条训练，冒烟用 |
| `--epochs` | 150 | 训练轮数 |
| `--batch` | 32 | batch size |
| `--lr` | 1e-4 | 初始学习率 |
| `--decay` / `--decay-every` | 0.85 / 10 | 每 10 轮学习率乘 0.85 |
| `--dev-frac` | 0.10 | 从训练集切 dev 的比例 |
| `--patience` | 30 | dev 多少轮不进步就停 |
| `--seed` | 1234 | 随机种子 |
| `--tag` | `full` | 结果子目录名 |
| `--threads` | 0 | 0 = 用全部 CPU 核 |

`evaluate.py` 另有 `--ckpt`（默认 `results/<tag>/best.pt`）和 `--split test|train`。

---

## 4. 产物

```text
results/<tag>/
├─ best.pt           # dev 最优权重（train.py）
├─ last.pt           # 最后一轮（train.py）
├─ history.json      # 每轮 train/dev loss、lr（train.py）
├─ run_config.json   # 本次参数 + N / 参数量（train.py）
├─ metrics.json      # 留出集指标（evaluate.py）
├─ pred_test.csv     # smiles / measured_s / predicted_s / error_s / n_atoms（evaluate.py）
└─ evaluation.png    # 预测-实测散点 + 残差直方图（evaluate.py）
```

`weights/full_best.pt` 与 `results/full/best.pt` 结构相同，可以直接用：

```bash
python evaluate.py --tag full_from_weights --ckpt weights/full_best.pt
```

---

## 5. 与完整研究脚本的差异

完整研究流水线包含很多对账、图示和本地文件依赖。这里只保留训练闭环，并做了四类改动：

1. **路径项目化**：不再引用 `E:\...` 绝对路径；数据默认读 `../upstream/GNN-RT/data/`，缓存写 `./data/cache/`，结果写 `./results/`。
2. **导入显式化**：原 `09_train.py` 用 `importlib` 按文件名加载 `08_model.py`，这里拆成 `model.py` + 普通 `import`；`evaluate.py` 同理。
3. **默认值去本地标签依赖**：原 `16_transfer.py` / `17_predict.py` 默认读一个本地标签文件，本包不设这个默认路径；迁移/预测请用 `for test/` 的公开格式或自己的数据。
4. **只留必要脚本**：`00_env`、`01_molecule`、`02_atom_to_id`、`03_wl`、`04_data_audit`、`06_batch`、`07_gnn` 等被合并进 `common.py` / `dataset.py`；对账、图示、conformal、tristate 等研究脚本不放进交付包。

因此，本目录的指标与参考指标一致，但**不是**对完整研究流水线的逐行复刻；差异都在“路径 / 导入 / 默认输入”层面，模型结构与训练超参未改。

---

## 6. 注意

- 首次 `dataset.py` 需要 RDKit 解析 8 万条 SMILES，几分钟属正常；之后直接读缓存。
- CPU 训练 150 轮耗时取决于核数；先用 2 万条、60 轮确认收敛趋势，再跑全量：

  ```bash
  python dataset.py --limit 20000
  python train.py --pkl data/cache/smrt_r1_n20000.pkl --limit 20000 --epochs 60 --batch 64 --tag small
  ```
- `configs/*.json` 是快照，不是 `--config` 入参；要改参数请直接传命令行。
- `keep340_best.pt` 的 `N=487`，不能直接套在 full 缓存（`N=477`）上评估；应用内由方法包自己的词表/权重配套使用。
- 缓存和 `results/` 都是生成物，不要提交到 Git。
