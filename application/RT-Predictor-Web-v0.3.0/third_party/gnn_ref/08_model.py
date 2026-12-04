"""07 —— 用 PyTorch 重写一遍，然后和原仓库"对数"

06 那个 numpy 版本是为了看懂公式。真正训练必须用 PyTorch，因为要 autograd。
这个脚本做四件事：

  1. 把 06 的五个公式翻译成 nn.Module（30 行）
  2. 把原仓库 repo/train.py 里的模型类 import 进来，喂同样的权重、同样的输入，
     看两个模型输出是否一致 —— 这叫"对账"，是复现别人代码最靠谱的手段
  3. 数参数
  4. 实测一次前向/反向要多久，为 08 的训练计划提供依据

跑法：python steps/08_model.py

注意文件末尾的 `if __name__ == "__main__":`。原仓库缺这个保护，
导致 device / layer_hidden / layer_output 三个全局变量只在直接运行时才存在，
一被 import 就报 NameError（下面第 2 节会把三个错全复现出来）。
"""

import importlib.util
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO = ROOT / "repo"
DIM, LAYER_GNN, LAYER_MLP = 48, 6, 6


# ================================================================ 1. 我们的模型
class Model(nn.Module):
    """06 里那五个公式，原样翻译成 nn.Module。

    和原仓库唯一的区别：
      * layer_gnn 存成 self.layer_gnn（原仓库用的是模块级全局变量，见第 2 节）
      * 不做 pad（拼 batch 在数据侧用 numpy 做完了，见 06）
    """

    def __init__(self, N, dim=DIM, layer_gnn=LAYER_GNN, layer_mlp=LAYER_MLP):
        super().__init__()
        self.layer_gnn = layer_gnn
        self.embed = nn.Embedding(N, dim)                                              # 公式 1
        self.W_gnn = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layer_gnn)])     # 公式 2
        self.W_mlp = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layer_mlp)])     # 公式 5
        self.out = nn.Linear(dim, 1)

    def encode(self, fps, adj, ns):
        """GNN 部分：原子向量 -> 一个分子向量 z。（迁移学习时冻的就是这一段）"""
        h = self.embed(fps)                                    # (总原子数, dim)
        for l in range(self.layer_gnn):
            msg = torch.relu(self.W_gnn[l](h))                 # 公式 2 上半
            h = F.normalize(msg + adj @ msg, p=2, dim=1)       # 公式 2 下半 + 公式 3
        return torch.stack([v.sum(0) for v in torch.split(h, ns)])   # 公式 4

    def head(self, z):
        """回归头：分子向量 -> 保留时间。"""
        for W in self.W_mlp:
            z = torch.relu(W(z))
        return self.out(z)                                     # (分子数, 1)

    def forward(self, fps, adj, ns):
        return self.head(self.encode(fps, adj, ns))


# ================================================================ 2. 载入原仓库
def load_repo():
    """把 repo/train.py 当模块加载进来，返回 (模块, 它的模型类)。"""
    sys.path.insert(0, str(REPO))          # 让 train.py 里的 `import preprocess` 能找到
    spec = importlib.util.spec_from_file_location("repo_train", REPO / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)           # 会顺带 import preprocess，打印一行 "The code uses a CPU..."
    return mod, mod.MolecularGraphNeuralNetwork


def main():
    repo_train, RepoModel = load_repo()

    with open(DATA / "cache" / "smrt_r1_full.pkl", "rb") as f:
        data = pickle.load(f)
    N = data["N"]
    items = data["train"][:5]

    ours = Model(N)
    repo = RepoModel(N, DIM, LAYER_GNN, LAYER_MLP)

    print("\n" + "=" * 78)
    print("1. 把原仓库的权重搬过来（逐个参数显式拷贝，看清对应关系）")
    print("=" * 78)
    print(f"{'我们的参数':<20}{'形状':>12}  ->  {'原仓库的参数':<26}{'形状':>12}")
    with torch.no_grad():
        ours.embed.weight.copy_(repo.embed_fingerprint.weight)
        print(f"{'embed.weight':<20}{str(tuple(ours.embed.weight.shape)):>12}  ->  "
              f"{'embed_fingerprint.weight':<26}{str(tuple(repo.embed_fingerprint.weight.shape)):>12}")
        for i in range(LAYER_GNN):
            ours.W_gnn[i].weight.copy_(repo.W_fingerprint[i].weight)
            ours.W_gnn[i].bias.copy_(repo.W_fingerprint[i].bias)
            print(f"{f'W_gnn[{i}].weight':<20}{str(tuple(ours.W_gnn[i].weight.shape)):>12}  ->  "
                  f"{f'W_fingerprint[{i}].weight':<26}"
                  f"{str(tuple(repo.W_fingerprint[i].weight.shape)):>12}")
        for i in range(LAYER_MLP):
            ours.W_mlp[i].weight.copy_(repo.W_output[i].weight)
            ours.W_mlp[i].bias.copy_(repo.W_output[i].bias)
        print(f"{'W_mlp[0..5]':<20}{'(6 层)':>12}  ->  {'W_output[0..5]':<26}{'(6 层)':>12}")
        ours.out.weight.copy_(repo.W_property.weight)
        ours.out.bias.copy_(repo.W_property.bias)
        print(f"{'out.weight':<20}{str(tuple(ours.out.weight.shape)):>12}  ->  "
              f"{'W_property.weight':<26}{str(tuple(repo.W_property.weight.shape)):>12}")
        ours.eval()
        repo.eval()

    # ============================================================ 3. 对账
    print("\n" + "=" * 78)
    print("2. 对账：同样的权重、同样的输入，两个模型输出必须一样")
    print("=" * 78)
    fps, adj, ns, _ = common.make_batch(items)
    fps_t = torch.from_numpy(fps.astype(np.int64))
    adj_t = torch.from_numpy(adj.astype(np.float32))
    with torch.no_grad():
        y_ours = ours(fps_t, adj_t, ns)

    # 原仓库 gnn() 的第一个输入是 SMILES 字符串（它只是原样传出去，不参与计算）
    data_batch = ([it[0] for it in items],
                  [torch.from_numpy(it[1].astype(np.int64)) for it in items],
                  [torch.from_numpy(it[2].astype(np.float32)) for it in items],
                  [it[3] for it in items])

    def call_repo():
        with torch.no_grad():
            _, z = repo.gnn(data_batch)
            return repo.mlp(z)

    print("先试原仓库的 forward —— 它会连着报三个错，这就是那三个坑：")
    # 原仓库把这三个量写成了模块级全局变量，却只在 `if __name__ == '__main__':` 里赋值。
    # 单独跑 train.py 没事，一旦 import 进来用就全炸 —— 复现别人代码时最常见的一类坑。
    NEEDED = [
        ("device", torch.device("cpu"),
         "pad() 里 `torch.FloatTensor(...).to(device)` 用的是模块级全局 device"),
        ("layer_hidden", LAYER_GNN,
         "gnn() 里 `for l in range(layer_hidden)` 没走 self.layer_hidden"),
        ("layer_output", LAYER_MLP,
         "mlp() 里 `for l in range(layer_output)` 同理"),
    ]
    for i, (name, value, why) in enumerate(NEEDED, 1):
        try:
            y_repo = call_repo()
            print(f"   第 {i} 次调用：通过")
            break
        except NameError as e:
            print(f"   坑 {i}: {type(e).__name__}: {e}")
            print(f"        -> {why}")
            setattr(repo_train, name, value)
            print(f"        补上 repo_train.{name} 再试")
    else:                                     # 三个都补完，还要再调一次才算真正跑通
        y_repo = call_repo()
        print("   第 4 次调用：通过")
    print(f"        OK，输出形状 {tuple(y_repo.shape)}")

    diff = (y_ours - y_repo).abs().max().item()
    print(f"\n  我们的模型  ŷ = {[round(v, 6) for v in y_ours.ravel().tolist()]}")
    print(f"  原仓库模型  ŷ = {[round(v, 6) for v in y_repo.ravel().tolist()]}")
    print(f"  最大绝对误差 {diff:.3e}")
    assert diff < 1e-5, "对账失败！两个模型的数学不一致"
    print("  对账通过 —— 我们重新实现的 GNN 和原论文代码是同一个函数。")

    # ============================================================ 4. 参数量
    print("\n" + "=" * 78)
    print("3. 参数量")
    print("=" * 78)
    n_ours = sum(p.numel() for p in ours.parameters())
    n_repo = sum(p.numel() for p in repo.parameters())
    print(f"我们的模型 {n_ours:,} 个参数；原仓库同结构 {n_repo:,} 个（N 相同时相等）")
    for name, p in ours.named_parameters():
        if ".bias" in name:
            continue
        print(f"  {name:<20}{str(tuple(p.shape)):>14}{p.numel():>10,}")
    n_emb = ours.embed.weight.numel()
    print(f"""
其中 {n_emb:,} 个（{n_emb / n_ours:.0%}）花在 embedding 上 —— 一个指纹一行 {DIM} 维向量。
GNN/MLP 每层只有 {DIM * DIM + DIM:,} 个参数。所以"词表大小"和"网络宽度"是同一个量级，
这也是为什么把 N 从 5000 降到 477 能让模型小 5 倍（见 07 结尾）。""")

    # ============================================================ 5. 计时
    print("=" * 78)
    print("4. 一次前向 + 反向要多久（batch=32）")
    print("=" * 78)
    fps32, adj32, ns32, ys32 = common.make_batch(data["train"][:32])
    fps32 = torch.from_numpy(fps32.astype(np.int64))
    adj32 = torch.from_numpy(adj32.astype(np.float32))
    y32 = torch.from_numpy(ys32.reshape(-1, 1))
    opt = torch.optim.Adam(ours.parameters(), lr=1e-4)

    def step(train):
        if train:
            opt.zero_grad()
            loss = F.mse_loss(ours(fps32, adj32, ns32), y32)
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                ours(fps32, adj32, ns32)

    for _ in range(3):
        step(True)
    t0 = time.perf_counter()
    for _ in range(10):
        step(True)
    t_train = (time.perf_counter() - t0) / 10
    t0 = time.perf_counter()
    for _ in range(10):
        step(False)
    t_eval = (time.perf_counter() - t0) / 10

    n_batch = (63164 + 31) // 32    # 向上取整：1,973 个满 batch + 1 个 28 条的尾巴 = 1,974
    print(f"块对角矩阵 {tuple(adj32.shape)}（{len(fps32)} 个原子）")
    print(f"{'训练一步（前向+反向+更新）':<28}{t_train * 1000:>8.1f} ms")
    print(f"{'推理一步（只有前向）':<28}{t_eval * 1000:>8.1f} ms")
    print(f"\n一轮 epoch = {n_batch:,} 个 batch（63,164 ÷ 32，最后一批 28 条）")
    print(f"按这个 batch 的速度估 ≈{n_batch * t_train / 60:.1f} 分钟/轮，150 轮 ≈{150 * n_batch * t_train / 3600:.1f} 小时")
    print("（实测 43.9 s/轮 → 1.8 小时。这里估得偏乐观：样本 batch 只有 1607 个原子，")
    print("  而块对角矩阵的代价是随原子数**平方**涨的，真实数据里有更大的分子）")


if __name__ == "__main__":
    main()
