"""GNN-RT 的 PyTorch 实现。

结构与上游 TensorFlow 版一一对应：
  embed(N, 48) -> 6 层消息传递 -> 按原子数求和 -> 6 层 MLP -> 1 个 RT 值

论文：Yang et al., Anal. Chem. 2021, 93, 10825-10833.
上游：https://github.com/Qiong-Yang/GNN-RT
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, LAYER_GNN, LAYER_MLP = 48, 6, 6


class Model(nn.Module):
    """GNN-RT 回归模型。

    forward(fps, adj, ns):
      fps: 所有分子的 WL 指纹 id 拼接 (总原子数,)
      adj: 块对角邻接矩阵 (总原子数, 总原子数)
      ns:  每个分子的重原子数，用于求和池化
    """

    def __init__(self, N, dim=DIM, layer_gnn=LAYER_GNN, layer_mlp=LAYER_MLP):
        super().__init__()
        self.layer_gnn = layer_gnn
        self.embed = nn.Embedding(N, dim)
        self.W_gnn = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layer_gnn)])
        self.W_mlp = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layer_mlp)])
        self.out = nn.Linear(dim, 1)

    def encode(self, fps, adj, ns):
        """GNN 部分：原子向量 -> 一个分子向量 z（迁移学习时冻结的就是这一段）。"""
        h = self.embed(fps)
        for l in range(self.layer_gnn):
            msg = torch.relu(self.W_gnn[l](h))
            h = F.normalize(msg + adj @ msg, p=2, dim=1)
        return torch.stack([v.sum(0) for v in torch.split(h, ns)])

    def head(self, z):
        """回归头：分子向量 -> 保留时间。"""
        for W in self.W_mlp:
            z = torch.relu(W(z))
        return self.out(z)

    def forward(self, fps, adj, ns):
        return self.head(self.encode(fps, adj, ns))
