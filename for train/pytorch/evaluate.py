"""在 SMRT 留出集上评估底座：指标 + 分箱 + 误差图。

跑法：
    python evaluate.py --tag full
    python evaluate.py --tag keep340 --ckpt weights/keep340_best.pt

产物：results/<tag>/metrics.json、pred_test.csv、evaluation.png
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")                      # 无界面环境必须用 Agg 后端
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from model import Model  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


# ================================================================ 指标
def metrics(y, p):
    """一组回归指标。y/p 都是秒。

    为什么论文报 MAE 而不是 MSE：MSE 的单位是秒²，量纲不直观；而且
    MSE 会被个别离群分子主导。MAE 就是"平均差了多少秒"，直接能换算成分钟。
    """
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    err = p - y
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "n": int(len(y)),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "R2": float(1 - ss_res / ss_tot),
        "median_AE": float(np.median(np.abs(err))),
        "MAPE_%": float((np.abs(err) / y).mean() * 100),
        "P90_AE": float(np.percentile(np.abs(err), 90)),
        "within_30s_%": float((np.abs(err) <= 30).mean() * 100),
        "within_60s_%": float((np.abs(err) <= 60).mean() * 100),
        "within_10%_%": float((np.abs(err) / y <= 0.10).mean() * 100),
    }


def bucket_report(y, p, edges, label, unit="", group=None):
    """
    按某个变量分箱，看每一箱的 MAE / MAPE。分箱给的是「模型在哪一段更差」。

    group=None 时按预测目标本身（RT）分箱；也可以传别的（比如分子大小），
    此时箱边界落在 group 上，但指标仍然算在 y / p 上 —— 这一点很容易写错：
    把 group 当成 y 传进去，MAPE 会算出 97% 这种荒唐值。
    """
    g = y if group is None else np.asarray(group)
    # 注意别用 np.digitize：它把「大于最后一个边界」的值归到 len(edges)-1 那一箱，
    # 结果是最后一箱永远空着、最大值挤进倒数第二箱。searchsorted(side="right") 才是想要的。
    idx = np.searchsorted(np.asarray(edges, dtype=float), g, side="right")
    print(f"\n  按{label}分箱：")
    print(f"    {'区间':<22}{'样本':>7}{'MAE(秒)':>11}{'MAPE':>9}")
    rows = []
    for b in range(len(edges) + 1):
        m = idx == b
        if m.sum() == 0:
            continue
        lo = f"{edges[b - 1]:.0f}" if b > 0 else "-inf"
        hi = f"{edges[b]:.0f}" if b < len(edges) else "+inf"
        r = {"range": f"{lo}~{hi}", "n": int(m.sum()),
             "MAE": float(np.abs(p[m] - y[m]).mean()),
             "MAPE": float((np.abs(p[m] - y[m]) / y[m]).mean() * 100)}
        rows.append(r)
        print(f"    {lo + ' ~ ' + hi + unit:<22}{r['n']:>7}{r['MAE']:>11.1f}{r['MAPE']:>8.1f}%")
    return rows


def make_plots(y, p, hist, out_dir, tag):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # 1) 预测 vs 实测
    ax = axes[0][0]
    ax.scatter(y, p, s=4, alpha=0.25, edgecolors="none")
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    ax.plot(lim, lim, "r--", lw=1, label="y = x")
    ax.axhline(np.median(y), color="gray", ls=":", lw=1, label="baseline (median)")
    ax.set_xlabel("measured RT (s)")
    ax.set_ylabel("predicted RT (s)")
    ax.set_title(f"Predicted vs measured — {tag}  MAE={np.abs(p - y).mean():.1f}s "
                 f"R2={metrics(y, p)['R2']:.3f}")
    ax.legend(fontsize=8)

    # 2) 残差分布
    ax = axes[0][1]
    err = p - y
    ax.hist(err, bins=80, color="steelblue", alpha=0.85)
    ax.axvline(0, color="r", ls="--", lw=1)
    ax.set_xlabel("residual = predicted - measured (s)")
    ax.set_ylabel("count")
    ax.set_title(f"Residual distribution  mean={err.mean():.1f}s  sd={err.std():.1f}s")

    # 3) 误差 vs 保留时间
    ax = axes[1][0]
    ax.scatter(y, np.abs(err), s=4, alpha=0.25, edgecolors="none", color="darkorange")
    ax.set_xlabel("measured RT (s)")
    ax.set_ylabel("|error| (s)")
    ax.set_title("Absolute error vs retention time")

    # 4) 训练曲线
    ax = axes[1][1]
    if hist:
        ep = np.arange(1, len(hist["train_mse"]) + 1)
        ax.plot(ep, np.sqrt(hist["train_mse"]), label="train RMSE")
        ax.plot(ep, hist["dev_mae"], label="dev MAE")
        ax.set_xlabel("epoch")
        ax.set_ylabel("seconds")
        ax.set_title("Training curve")
        ax.legend(fontsize=8)
        if len(ep) > 1:
            ax2 = ax.twinx()
            ax2.plot(ep, hist["lr"], color="gray", ls=":", lw=1)
            ax2.set_ylabel("lr", color="gray")
    else:
        ax.axis("off")

    fig.tight_layout()
    path = out_dir / "evaluation.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--pkl", default=str(ROOT / "data" / "cache" / "smrt_r1_full.pkl"))
    ap.add_argument("--ckpt", default="", help="默认用 results/<tag>/best.pt")
    ap.add_argument("--split", default="test", choices=["test", "train"], help="在哪个集合上评估")
    args = ap.parse_args()

    out_dir = RESULTS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt) if args.ckpt else out_dir / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})

    with open(args.pkl, "rb") as f:
        cached = pickle.load(f)
    N = ckpt["N"]
    items = cached[args.split]

    model = Model(N)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print("=" * 78)
    print(f"评估 {args.tag}  ·  {args.split} 集  ·  {ckpt_path}")
    print("=" * 78)
    # last.pt 是训练脚本每轮覆盖写的，里面没有 dev_mae 这一项，这里不能硬取
    if "dev_mae" in ckpt:
        print(f"权重来自第 {ckpt.get('epoch', '?')} 轮（训练时的 dev MAE {ckpt['dev_mae']:.1f} s）")
    else:
        print(f"权重来自第 {ckpt.get('epoch', '?')} 轮（这个检查点没记录 dev MAE）")
    print(f"样本 {len(items):,} 条，词表 N = {N}")

    # ---- 推理（分批，避免一次性拼出巨大的块对角矩阵）
    preds = []
    with torch.no_grad():
        for i in range(0, len(items), 128):
            chunk = items[i:i + 128]
            fps, adj, ns, _ = common.make_batch(chunk)
            out = model(torch.from_numpy(fps.astype(np.int64)),
                        torch.from_numpy(adj.astype(np.float32)), ns)
            preds.append(out.numpy().ravel())
    p = np.concatenate(preds)
    y = np.array([it[4] for it in items], dtype=np.float64)

    m = metrics(y, p)
    train_y = np.array([it[4] for it in cached["train"]], dtype=np.float64)
    base = float(np.median(train_y))
    base_mae = float(np.abs(y - base).mean())

    print("\n整体指标（单位：秒）")
    print(f"  MAE            {m['MAE']:>9.1f}   （{m['MAE'] / 60:.2f} 分钟）")
    print(f"  RMSE           {m['RMSE']:>9.1f}")
    print(f"  R²             {m['R2']:>9.3f}")
    print(f"  中位绝对误差    {m['median_AE']:>9.1f}")
    print(f"  MAPE           {m['MAPE_%']:>9.2f} %")
    print(f"  90 分位误差     {m['P90_AE']:>9.1f}")
    print(f"  |误差|≤30 s     {m['within_30s_%']:>9.1f} %")
    print(f"  |误差|≤60 s     {m['within_60s_%']:>9.1f} %")
    print(f"  相对误差≤10 %   {m['within_10%_%']:>9.1f} %")
    print(f"\n  对照：全部猜训练集中位数 {base:.0f} s，MAE = {base_mae:.1f} s"
          f"  →  模型好 {base_mae / m['MAE']:.2f} 倍")

    rows_rt = bucket_report(y, p, [600, 750, 900, 1050], "保留时间", " s")
    ns_atoms = np.array([it[3] for it in items])
    rows_ns = bucket_report(y, p, [35, 45, 55, 70], "含氢原子数", " 个", group=ns_atoms)

    # ---- 最差的几个分子
    ae = np.abs(p - y)
    worst = np.argsort(-ae)[:8]
    print("\n  误差最大的 8 个分子：")
    print(f"    {'实测':>7}{'预测':>8}{'误差':>8}   SMILES")
    for i in worst:
        print(f"    {y[i]:>7.0f}{p[i]:>8.0f}{p[i] - y[i]:>+8.0f}   {items[i][0][:56]}")

    # ---- 外推检查
    lo, hi = train_y.min(), train_y.max()
    out_of_range = (y < lo) | (y > hi)
    if out_of_range.any():
        print(f"\n  外推检查：训练集 RT 范围 {lo:.0f}~{hi:.0f} s，测试集有 "
              f"{out_of_range.sum()} 条落在外边，它们的 MAE = "
              f"{ae[out_of_range].mean():.1f} s（其余 {ae[~out_of_range].mean():.1f} s）")
    else:
        print(f"\n  外推检查：训练集 RT 范围 {lo:.0f}~{hi:.0f} s，测试集 {len(y)} 条"
              f"全部落在范围内 —— 这个数据集**没有**外推考验，别指望它能预测范围外的 RT")

    # ---- 存盘
    hist_path = out_dir / "history.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else None
    plot_path = make_plots(y, p, hist, out_dir, args.tag)

    with open(out_dir / "pred_test.csv", "w", encoding="utf-8", newline="") as f:
        f.write("smiles,measured_s,predicted_s,error_s,n_atoms\n")
        for i in range(len(y)):
            f.write(f"{items[i][0]},{y[i]:.2f},{p[i]:.2f},{p[i] - y[i]:.2f},{ns_atoms[i]}\n")

    (out_dir / "metrics.json").write_text(json.dumps({
        "tag": args.tag, "split": args.split, "ckpt": str(ckpt_path),
        "overall": m, "baseline_mae": base_mae, "baseline_value": base,
        "by_rt": rows_rt, "by_size": rows_ns,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n轨迹图 {plot_path}")
    print(f"指标 {out_dir / 'metrics.json'}    逐条预测 {out_dir / 'pred_test.csv'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
