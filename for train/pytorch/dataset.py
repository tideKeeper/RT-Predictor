"""把 SMRT 文本数据变成训练缓存。

产物：data/cache/smrt_r1_full.pkl（或 smrt_r1_n2000.pkl）
  {"train": [...], "test": [...], "vocab": {...}, "N": 477, "radius": 1}
每条样本是 (smiles, fingerprint_ids, adjacency, n_atoms, rt_seconds)。

输入默认取 ../upstream/GNN-RT/data/（GitHub 上游仓库自带的数据）。
词表只在训练集上建，测试集复用同一份词表，没见过的指纹压成 UNK。

跑法：
    python dataset.py                 # 全量
    python dataset.py --limit 2000    # 小样本，冒烟用
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import RDLogger

sys.stdout.reconfigure(encoding="utf-8")
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = DATA / "cache"
UPSTREAM_DATA = ROOT.parent / "upstream" / "GNN-RT" / "data"


def featurize_rows(rows, vocab, radius, clamp=None):
    """一批 (smiles, y) -> [(smiles, fp, adj, n, y), ...]

    clamp 给定时，凡是 >= clamp 的指纹 ID 一律压成 clamp（也就是 UNK）。
    只在"用冻结词表处理新数据"时用，训练集不传。
    """
    out, fail, unseen_atoms, unseen_mols = [], 0, 0, 0
    for smi, y in rows:
        r = common.featurize_smiles(
            smi, vocab["atom"], vocab["bond"], vocab["fingerprint"], vocab["edge"], radius
        )
        if r is None:
            fail += 1
            continue
        fp, adj, n = r
        if clamp is not None:
            hit = fp >= clamp
            unseen_atoms += int(hit.sum())
            unseen_mols += int(hit.any())
            fp = np.minimum(fp, clamp)      # <- UNK 就这么一行
        out.append((smi,
                    fp.astype(np.int32),
                    np.asarray(adj, dtype=np.uint8),
                    int(n),
                    float(y)))
    return out, {"fail": fail, "unseen_atoms": unseen_atoms, "unseen_mols": unseen_mols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只用前 N 个训练分子（冒烟用）")
    ap.add_argument("--radius", type=int, default=1)
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--data-dir", default=str(UPSTREAM_DATA),
                    help="SMRT_train_set.txt / SMRT_test_set.txt 所在目录")
    args = ap.parse_args()
    src = Path(args.data_dir)
    if not (src / "SMRT_train_set.txt").exists():
        raise SystemExit(f"找不到 {src / 'SMRT_train_set.txt'}；"
                         "请确认 for train/upstream/GNN-RT/data/ 存在，或用 --data-dir 指定")

    CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"r{args.radius}_" + (f"n{args.limit}" if args.limit else "full")
    out_path = CACHE / f"smrt_{tag}.pkl"

    # ---------------------------------------------------------- 1. 训练集 + 建词表
    print("=" * 78)
    print("1. 读训练集、建词表")
    print("=" * 78)
    print(f"输入 {src}")
    t0 = time.time()
    rows = common.load_smiles(src / "SMRT_train_set.txt", limit=args.limit)
    print(f"读到 {len(rows):,} 条（已丢掉含 '.' 的混合物 SMILES）")

    vocab = common.new_vocab()
    train, st = featurize_rows(rows, vocab, args.radius)
    t1 = time.time()

    n_atom, n_bond = len(vocab["atom"]), len(vocab["bond"])
    n_fp, n_edge = len(vocab["fingerprint"]), len(vocab["edge"])
    UNK = n_fp
    N = n_fp + 1
    print(f"特征化完成：{t1 - t0:.1f} s（{(t1 - t0) / len(train) * 1000:.2f} ms/分子），"
          f"失败 {st['fail']} 条")
    print(f"词表规模：atom={n_atom}  bond={n_bond}  fingerprint={n_fp}  edge={n_edge}")
    print(f"\n>>> embedding 行数 N = {n_fp} + 1(UNK) = {N}")
    print(""">>> 原仓库写死 N=5000，比实际需要大 10 倍 —— 多出来的 4500 行永远
        拿不到梯度，是纯粹浪费。N 不是超参，它是词表大小，必须由数据算出来。""")

    # ---------------------------------------------------------- 2. 测试集：冻结词表
    test, test_st = [], {"fail": 0, "unseen_atoms": 0, "unseen_mols": 0}
    if not args.no_test:
        print("\n" + "=" * 78)
        print("2. 测试集：用训练集的词表（冻结），没见过的指纹压成 UNK")
        print("=" * 78)
        t2 = time.time()
        test_rows = common.load_smiles(src / "SMRT_test_set.txt")
        frozen = {k: dict(v) for k, v in vocab.items()}   # 拷贝，别污染训练集词表
        test, test_st = featurize_rows(test_rows, frozen, args.radius, clamp=UNK)
        t3 = time.time()
        total_atoms = sum(len(x[1]) for x in test)
        print(f"读到 {len(test_rows):,} 条，特征化 {t3 - t2:.1f} s，失败 {test_st['fail']} 条")
        print(f"冻结词表里没有的指纹：出现在 {test_st['unseen_mols']:,} 个分子里"
              f"（占 {test_st['unseen_mols'] / max(len(test), 1) * 100:.1f}%），"
              f"共 {test_st['unseen_atoms']:,} 个原子"
              f"（占 {test_st['unseen_atoms'] / max(total_atoms, 1) * 100:.2f}%）")
        print(f"词表在测试集上「想要」长到 {len(frozen['fingerprint'])} "
              f"-> 新增 {len(frozen['fingerprint']) - n_fp} 种指纹")
        print("""
为什么必须这样处理？
  原仓库的做法是：加载训练集词表，遇到新指纹就**追加新 ID**。
  于是测试集里那些新子结构拿到的是**随机初始化、从未被训练过**的 embedding
  —— 等于给模型输入噪声，而且 N 必须预留足够大的空位才不越界
  （这才是 N=5000 的真正来由）。

  我们改成 UNK：所有没见过的结构共享同一行（也就是 476 号）。
  说实话：这一行在训练时**从没被索引到**，所以它的向量还是随机初值 ——
  严格讲它跟"随机噪声"是一回事。但它换来三件确定的好处：
    1) 不越界，N 不必预留 4500 行空位；
    2) 同一个未知结构每次都拿同一行，输出**可复现**；
    3) 能数出来（那就是预测时打的 "UNK 占比"）。
  代价：不同的未知结构被当成同一个。
  真想把这一行训练出来也不难：训练时随机把少量原子替换成 UNK（见延伸实验）。""")

    # ---------------------------------------------------------- 3. 存盘
    print("\n" + "=" * 78)
    print("3. 存缓存")
    print("=" * 78)
    payload = {
        "radius": args.radius,
        "n_fp": n_fp,
        "N": N,
        "UNK": UNK,
        "vocab": vocab,
        "train": train,
        "test": test,
        "stats": {"train": st, "test": test_st},
    }
    t4 = time.time()
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    t5 = time.time()
    size_mb = out_path.stat().st_size / 1e6
    print(f"写入 {out_path}  ({size_mb:.0f} MB, {t5 - t4:.1f} s)")

    # ---------------------------------------------------------- 4. 体检
    print("\n" + "=" * 78)
    print("4. 体检")
    print("=" * 78)
    ns = np.array([x[3] for x in train])
    ys = np.array([x[4] for x in train])
    print(f"{'':<16}{'训练集':>14}{'测试集':>14}")
    print(f"{'分子数':<16}{len(train):>14,}{len(test):>14,}")
    print(f"{'原子数 均值':<16}{ns.mean():>14.1f}"
          f"{(np.mean([x[3] for x in test]) if test else 0):>14.1f}")
    print(f"{'原子数 最大':<16}{ns.max():>14}{(max([x[3] for x in test]) if test else 0):>14}")
    print(f"{'RT 最小 (s)':<16}{ys.min():>14.1f}"
          f"{(min([x[4] for x in test]) if test else 0):>14.1f}")
    print(f"{'RT 中位 (s)':<16}{np.median(ys):>14.1f}"
          f"{(np.median([x[4] for x in test]) if test else 0):>14.1f}")
    print(f"{'RT 最大 (s)':<16}{ys.max():>14.1f}"
          f"{(max([x[4] for x in test]) if test else 0):>14.1f}")
    print(f"\n注意 RT 的量级：中位 {np.median(ys) / 60:.1f} 分钟。"
          f"很多人会担心「直接用 MSE 回归秒数，梯度被大值主导」——")
    print("我们实测是**不归一化也能收敛**（lr=1e-4 + Adam，RT 只有 340~1472 秒，"
          "量级差 4 倍，不算悬殊）。")
    print("预测 log(RT) 或 z-score 是常见改法，属于 延伸实验，不是必须。")

    smi, fp, adj, n, y = train[0]
    print(f"\n抽查第一条：{smi}  fp{fp.shape}{fp.dtype}  adj{adj.shape}{adj.dtype}  "
          f"n={n}  y={y}")
    print(f"fp 的取值范围 [{fp.min()}, {fp.max()}]，必须 < N={N}；"
          f"adj 只有 {np.unique(adj)}")
    assert fp.max() < N, "指纹 ID 超出 embedding 行数！"
    assert fp.shape[0] == adj.shape[0] == n, "指纹和邻接矩阵没对齐！"
    print("两项断言通过。")


if __name__ == "__main__":
    main()
