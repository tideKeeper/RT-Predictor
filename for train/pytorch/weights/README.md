# 底座权重

两个权重都是 GNN-RT PyTorch 复刻的 `Model` state_dict，结构一致，差别在训练口径与 `N`（embedding 行数）。**不能混用缓存**：`N` 对不上会直接报 shape mismatch。

| 文件 | 大小 | SHA256 | N | 参数量 | 训练口径 | SMRT 留出 |
| --- | ---: | --- | ---: | ---: | --- | --- |
| `full_best.pt` | 235,759 B | `C6F8157CC23C3AC68BD2AEA49AA68C0E081775D2C026F3C74C251757044F4D42` | 477 | 51,169 | 删除 RT < 340 s 的死体积峰；70,182 / 7,798 | MAE **39.12 s**，R² **0.8558** |
| `keep340_best.pt` | 238,127 B | `51F96CAC1F06D400CD8D17647E7D06B4D821C3E6DCA6BDAD6AF4381454C7F77D` | 487 | 51,649 | 保留死体积峰；71,937 / 7,993 | MAE **48.07 s**，R² 0.8288 |

校验：

```bash
sha256sum weights/full_best.pt weights/keep340_best.pt
# Windows
certutil -hashfile weights\full_best.pt SHA256
certutil -hashfile weights\keep340_best.pt SHA256
```

---

## 用哪个

- **复现 SMRT 留出指标**：用 `full_best.pt` + `data/cache/smrt_r1_full.pkl`。
  ```bash
  python evaluate.py --tag full_from_weights --ckpt weights/full_best.pt
  ```
- **迁移学习底座**：用 `keep340_best.pt`。应用里的 `models/base/keep340_best.pt` 就是它（SHA 相同），因为保留死体积峰让低 RT 段的表示更完整，冻结底座、只训回归头即可适配新方法，适合作为小样本迁移的底座。
- `keep340_best.pt` 需要 `N=487` 的 keep340 缓存才能复算留出集；本包未附该缓存的精确清洗脚本。不要把它套在 full 缓存上评估。

---

## 来源与许可

- 结构：6 层 GNN（dim 48）+ 6 层 MLP，与上游 GNN-RT（Yang et al., *Anal. Chem.* 2021）逐层对应。
- 训练：本包 `for train/pytorch/train.py`，超参见 `for train/pytorch/configs/run_config_*.json`。
- 上游代码与数据的许可是 **AGPL-3.0**；权重随上游工作派生，对外分发前请确认许可与署名要求。
- 这两个权重只针对 SMRT 公开数据训练。
