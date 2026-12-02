"""common.py —— GNN-RT 数据管线的全部底层函数（只依赖 numpy + rdkit）

设计原则（刻意"不封装"）：
  1. 没有类、没有 config 文件、没有模块级全局字典
  2. 四个词表是普通 dict，由调用者显式创建、显式传参
  3. 不 import torch —— 特征化和训练是两件独立的事，别绑在一起

和原仓库 repo/preprocess.py 的差别只有三处，都是"把隐式变显式"：
  - 词表：模块级 defaultdict(lambda: len(dict)) -> 调用者传入的普通 dict
  - 设备：模块级 device -> 这里根本不碰 tensor
  - 报错：SMILES 解析失败 -> 返回 None，而不是抛异常

读懂这个文件 = 读懂了 GNN-RT 的数据预处理。
"""

from collections import defaultdict

import numpy as np
from rdkit import Chem


# ---------------------------------------------------------------- 读数据
def load_smiles(path, limit=None):
    """读 SMRT 格式：首行表头，之后每行 `SMILES<TAB>RT`，RT 单位秒。

    原仓库在这里顺手丢掉"含 . 的 SMILES"（盐、混合物、多组分），
    否则加氢后会出现孤立原子，指纹数组长度和邻接矩阵对不上。
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            smi, rt = parts
            if "." in smi:
                continue
            rows.append((smi, float(rt)))
            if limit and len(rows) >= limit:
                break
    return rows


# ---------------------------------------------------------------- 词表
def new_vocab():
    """建一套空词表。

    原仓库把它们写成模块级全局变量，于是"训练集建了什么词表"这件事
    被隐藏在了 import 副作用里。这里显式创建，你会清楚知道：
    词表是"数据的属性"，不是"代码的属性"。
    """
    return {"atom": {}, "bond": {}, "fingerprint": {}, "edge": {}}


def id_of(vocab, key):
    """词表的唯一动作：见过的 key 返回旧 ID，没见过的分配新 ID。

    整个"离散化"就只有这一行。注意 ID 是按出现顺序 0,1,2,... 递增的，
    所以词表大小 == 处理完数据后 len(vocab)。
    """
    if key not in vocab:
        vocab[key] = len(vocab)
    return vocab[key]


# ---------------------------------------------------------------- 原子
def create_atoms(mol, atom_vocab):
    """把每个原子的元素符号映射成整数 ID。

    芳香性被编码进 key：苯环上的碳是 ('C','aromatic')，和普通 sp3 碳
    ('C',) 是两个不同的 ID。这是"同一个元素、不同化学环境"的第一层区分。
    """
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    for a in mol.GetAromaticAtoms():
        i = a.GetIdx()
        atoms[i] = (atoms[i], "aromatic")
    return np.array([id_of(atom_vocab, a) for a in atoms], dtype=np.int64)


# ---------------------------------------------------------------- 键
def create_ijbonddict(mol, bond_vocab):
    """邻接表：{原子 i: [(邻居 j, 键类型 id), ...]}，无向图两个方向都存。

    注意这里用的是"键类型 ID"而不是"键长/键角"这类连续特征 ——
    整个模型从头到尾只有 Embedding，输入必须是整数。
    """
    i_jbond_dict = defaultdict(list)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bond = id_of(bond_vocab, str(b.GetBondType()))
        i_jbond_dict[i].append((j, bond))
        i_jbond_dict[j].append((i, bond))
    return i_jbond_dict


# ---------------------------------------------------------------- 指纹
def extract_fingerprints(atoms, i_jbond_dict, fingerprint_vocab, edge_vocab, radius=1):
    """Weisfeiler-Lehman 哈希：把"原子 + 它的 1 跳环境"压成一个整数 ID。

    radius=1 时只迭代一轮，每个新的指纹是：
        (自己的原子 ID, 排好序的 [(邻居原子 ID, 边 ID), ...])

    为什么排序：邻居的顺序不该影响"这是不是一个相同的局部结构"。
    这也是为什么哈希能共享 —— 'C 连着 2 个 C 和 1 个 O' 这类模式
    在整个数据集里只会占一个 ID。
    """
    if len(atoms) == 1 or radius == 0:
        return np.array([id_of(fingerprint_vocab, int(a)) for a in atoms], dtype=np.int64)

    nodes = [int(a) for a in atoms]
    i_jedge_dict = i_jbond_dict

    for _ in range(radius):
        # 1) 更新节点指纹：自己的旧 ID + 邻居的旧 ID 和边
        nodes_ = []
        for i, j_edge in i_jedge_dict.items():
            neighbors = tuple(sorted((nodes[j], edge) for j, edge in j_edge))
            nodes_.append(id_of(fingerprint_vocab, (nodes[i], neighbors)))

        # 2) 更新边 ID：一条边由"两端节点"共同决定
        i_jedge_dict_ = defaultdict(list)
        for i, j_edge in i_jedge_dict.items():
            for j, edge in j_edge:
                both_side = tuple(sorted((nodes[i], nodes[j])))
                edge_ = id_of(edge_vocab, (both_side, edge))
                i_jedge_dict_[i].append((j, edge_))

        nodes = nodes_
        i_jedge_dict = i_jedge_dict_

    return np.array(nodes, dtype=np.int64)


# ---------------------------------------------------------------- 组装
def featurize_smiles(smiles, atom_vocab, bond_vocab, fingerprint_vocab, edge_vocab, radius=1):
    """一个 SMILES -> (指纹数组, 邻接矩阵, 原子数)。猜错就返回 None。

    返回的 fp 长度必须等于原子数，否则后续按 atom 对齐会全错。
    加氢之后每个原子都有邻居，所以对合法分子这个等式成立；
    对含孤立原子的分子（如盐）不成立 —— 原仓库靠"丢弃含 . 的 SMILES"规避。
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)

    atoms = create_atoms(mol, atom_vocab)
    i_jbond_dict = create_ijbonddict(mol, bond_vocab)
    fp = extract_fingerprints(atoms, i_jbond_dict, fingerprint_vocab, edge_vocab, radius)
    adj = np.asarray(Chem.GetAdjacencyMatrix(mol), dtype=np.float32)

    if len(fp) != len(atoms):
        return None
    return fp, adj, len(atoms)


# ---------------------------------------------------------------- 拼 batch
def make_batch(items):
    """[(smiles, fp, adj, n, y), ...] -> 一个大 batch（块对角）

    这是原仓库 pad() 的等价实现。拼的规则只有一条：
    第 k 个分子占 [offset, offset+n_k) 这一段，它的邻接矩阵原样贴在这段的对角线上。

    返回 (fps, adj, ns, ys)：
        fps  所有分子的指纹首尾相接，形状 (总原子数,)
        adj  (总原子数, 总原子数) 的块对角 0/1 矩阵
        ns   [n1, n2, ...]，池化时按它切回每个分子
    """
    fps = np.concatenate([it[1] for it in items])
    total = fps.shape[0]
    adj = np.zeros((total, total), dtype=np.uint8)
    offset = 0
    for it in items:
        n = it[3]
        adj[offset:offset + n, offset:offset + n] = it[2]
        offset += n
    ns = [it[3] for it in items]
    ys = np.array([it[4] for it in items], dtype=np.float32)
    return fps, adj, ns, ys
