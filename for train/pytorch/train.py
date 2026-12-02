"""训练 GNN-RT 底座。

跑法：
    python train.py --limit 2000 --epochs 5          # 冒烟，约 10 秒
    python train.py --limit 20000 --epochs 60 --batch 64
    python train.py                                  # 全量 150 轮

产物：results/<tag>/best.pt、last.pt、history.json、run_config.json
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from model import Model, DIM, LAYER_GNN, LAYER_MLP  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


# ================================================================ 0. 参数
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pkl", default=str(ROOT / "data" / "cache" / "smrt_r1_full.pkl"))
    p.add_argument("--limit", type=int, default=0, help="只用前 N 条训练（0 = 全量），冒烟用")
    p.add_argument("--epochs", "-e", type=int, default=150)
    p.add_argument("--batch", "-b", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--decay", type=float, default=0.85)
    p.add_argument("--decay-every", type=int, default=10)
    p.add_argument("--dev-frac", type=float, default=0.10)
    p.add_argument("--patience", type=int, default=30, help="dev 多少轮没进步就停")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tag", default="full")
    p.add_argument("--threads", type=int, default=0, help="0 = 用全部 CPU 核")
    return p.parse_args()


# ================================================================ 1. 数据
def split_indices(n, dev_frac, seed):
    """按固定种子切 训练/验证。原仓库 split_dataset 用的是 np.random.seed(1234) + permutation。"""
    idx = np.random.default_rng(seed).permutation(n)
    n_dev = int(n * dev_frac)
    return idx[n_dev:], idx[:n_dev]


def to_tensors(items):
    """(smiles, fp, adj, n, y) 列表 -> 可以直接喂给模型的张量。

    真正的"拼接"发生在 common.make_batch（见 06），这里只做 numpy -> torch。
    adj 在缓存里是 uint8（省 4 倍内存），喂模型前才升成 float32。
    """
    fps, adj, ns, ys = common.make_batch(items)
    return (torch.from_numpy(fps.astype(np.int64)),
            torch.from_numpy(adj.astype(np.float32)),
            ns,
            torch.from_numpy(ys.reshape(-1, 1)))


def batch_iter(indices, batch, rng, drop_last=False):
    """把下标切成小批。最后一个不满 batch 的批次：drop_last 决定丢不丢。"""
    order = rng.permutation(indices)
    stop = len(order) - batch + 1 if drop_last else len(order)
    for i in range(0, stop, batch):
        yield order[i:i + batch]


# ================================================================ 2. 一个 epoch / 一次评估
def run_epoch(model, opt, data, indices, batch, rng):
    """训练一个 epoch，返回样本平均的 MSE（= 论文里的"损失"，单位是秒²）。"""
    model.train()
    total_loss, total_n = 0.0, 0
    for idx in batch_iter(indices, batch, rng):
        items = [data[i] for i in idx]
        fps, adj, ns, y = to_tensors(items)

        opt.zero_grad()
        pred = model(fps, adj, ns)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()

        total_loss += loss.item() * len(idx)
        total_n += len(idx)
    return total_loss / total_n


@torch.no_grad()
def evaluate_mae(model, data, indices, batch=64):
    """评估：返回 MAE（秒）。这是论文报的指标。"""
    model.eval()
    sae, n = 0.0, 0
    for i in range(0, len(indices), batch):
        items = [data[j] for j in indices[i:i + batch]]
        fps, adj, ns, y = to_tensors(items)
        pred = model(fps, adj, ns)
        sae += (pred - y).abs().sum().item()
        n += len(items)
    return sae / n


# ================================================================ 3. 主流程
def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = RESULTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 读缓存（04 的产物）
    with open(args.pkl, "rb") as f:
        cached = pickle.load(f)
    N, radius, vocab = cached["N"], cached["radius"], cached["vocab"]
    train_all = cached["train"]
    if args.limit:
        train_all = train_all[:args.limit]
    n = len(train_all)
    tr_idx, dev_idx = split_indices(n, args.dev_frac, args.seed)

    ys = np.array([it[4] for it in train_all], dtype=np.float32)
    print("=" * 78)
    print("数据")
    print("=" * 78)
    print(f"缓存    {args.pkl}")
    print(f"分子    {n:,} 条（训练 {len(tr_idx):,} / 验证 {len(dev_idx):,}）")
    print(f"词表    {len(vocab['fingerprint'])} 个指纹 -> N = {N}（含 1 个 UNK 位）  radius={radius}")
    print(f"RT      中位 {np.median(ys):.1f} s，标准差 {ys.std():.1f} s")

    # ---- 建模型
    model = Model(N, DIM, LAYER_GNN, LAYER_MLP)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"模型    {n_par:,} 个参数  dim={DIM} gnn={LAYER_GNN} 层 mlp={LAYER_MLP} 层")

    # ---- 一条"不用模型"的基线：全都猜训练集中位数
    baseline = float(np.median(ys[tr_idx]))
    dev_arr = np.array([train_all[i][4] for i in dev_idx], dtype=np.float32)
    base_mae = float(np.abs(dev_arr - baseline).mean())
    print(f"\n基线    全部猜 {baseline:.0f} s，验证集 MAE = {base_mae:.1f} s")
    print("        模型的 MAE 必须明显低于这个数，才算学到了东西。\n")

    print("=" * 78)
    print("训练")
    print("=" * 78)
    print(f"{'轮':>4} {'train MSE(秒²)':>16} {'train RMSE(秒)':>15} {'dev MAE(秒)':>13} "
          f"{'lr':>9} {'耗时':>7}")
    rng = np.random.default_rng(args.seed)

    history = {"train_mse": [], "dev_mae": [], "lr": [], "sec": []}
    best_mae, best_ep, best_state = float("inf"), -1, None
    lr = args.lr
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_mse = run_epoch(model, opt, train_all, tr_idx, args.batch, rng)
        dev_mae = evaluate_mae(model, train_all, dev_idx)
        sec = time.perf_counter() - t0

        history["train_mse"].append(train_mse)
        history["dev_mae"].append(dev_mae)
        history["lr"].append(lr)
        history["sec"].append(sec)

        star = ""
        if dev_mae < best_mae - 1e-6:                 # ← 原仓库的 bug 就在这一行
            best_mae, best_ep = dev_mae, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            star = " *"
            torch.save({"state_dict": best_state, "N": N, "radius": radius,
                        "vocab": vocab, "epoch": ep, "dev_mae": dev_mae,
                        "config": vars(args)}, out_dir / "best.pt")

        print(f"{ep:>4} {train_mse:>16,.1f} {train_mse ** 0.5:>15.1f} {dev_mae:>13.1f} "
              f"{lr:>9.2e} {sec:>6.1f}s{star}", flush=True)

        # ---- 学习率衰减：每 decay_every 轮乘一次（原仓库的做法）
        if ep % args.decay_every == 0:
            lr *= args.decay
            for g in opt.param_groups:
                g["lr"] = lr

        # ---- 早停
        if ep - best_ep >= args.patience:
            print(f"\n验证集 {args.patience} 轮没有进步，提前停止（最优在第 {best_ep} 轮）")
            break

    total = time.perf_counter() - t_start

    # ---- 收尾
    torch.save({"state_dict": model.state_dict(), "N": N, "radius": radius,
                "vocab": vocab, "epoch": len(history["dev_mae"]), "config": vars(args)},
               out_dir / "last.pt")
    (out_dir / "history.json").write_text(
        json.dumps({"tag": args.tag, "baseline_mae": base_mae, "baseline_value": baseline,
                    **history}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "run_config.json").write_text(
        json.dumps({"args": vars(args), "N": N, "n_train": len(tr_idx),
                    "n_dev": len(dev_idx), "n_params": n_par, "radius": radius},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"最优 dev MAE {best_mae:.1f} s（第 {best_ep} 轮），基线 {base_mae:.1f} s，"
          f"好 {base_mae / best_mae:.2f} 倍")
    print(f"总耗时 {total / 60:.1f} 分钟，平均每轮 {total / len(history['dev_mae']):.1f} s")
    print(f"产物 {out_dir}\\best.pt（最优权重）、last.pt（最后一轮）、history.json")
    print("=" * 78)


if __name__ == "__main__":
    main()
