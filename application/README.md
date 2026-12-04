# application · RT-Predictor Web v0.3.0

本目录是 **RT-Predictor 网页版 v0.3.0** 的完整发布包（2026-12-04 构建），Windows 10/11 64 位，免安装。所有计算在本机完成，不需要 Python，也不需要联网。

本版本同步了集成界面：首页即应用本体，新增「原理与指引」页，侧边栏按方法分组；本地版没有人机验证码、没有会话隔离与定时清理，模型与运行记录长期保存在 `userdata/`，并支持模型 zip 导出/导入。

> 入口：`RT-Predictor-Web-v0.3.0/RT-Predictor.exe`
>
> 完整操作手册：`RT-Predictor-Web-v0.3.0/README.md`

---

## 1. 启动

1. 把 `RT-Predictor-Web-v0.3.0/` 整个目录放在本地磁盘（例如 `D:\RT-Predictor-Web-v0.3.0`）。**不要**在压缩包里直接双击。
2. 双击 **`RT-Predictor.exe`**。启动器会在后台拉起服务，不弹命令行窗口。
3. 托盘出现图标后，通常 **5–20 秒**自动打开 `http://127.0.0.1:8765/`；首次解压或杀毒软件扫描时可能需要 20–40 秒。
4. 关闭浏览器不会退出；右键托盘图标 → **退出**。

如果浏览器没自动打开：右键托盘 → **打开界面**。首次运行遇到 SmartScreen，点「更多信息 → 仍要运行」。

---

## 2. 目录里有什么

```text
RT-Predictor-Web-v0.3.0/
├─ RT-Predictor.exe          # 启动器：双击这个
├─ RT-Predictor-core.exe     # 后台服务：由启动器调用，不要直接双击
├─ _internal/                # Python / PyTorch / RDKit 运行时
├─ models/                   # 4 个内置模型 + index.json + SHA256SUMS
├─ data/                     # 5 个公开方法包 + RepoRT 柱参数
├─ third_party/              # 两步法官方推理代码
├─ examples/                 # AG-0505 的 A/B 示例与预期指标
├─ README.md                 # 完整手册
├─ THIRD_PARTY_NOTICES.md    # 第三方组件清单
├─ SHA256SUMS.txt            # 文件完整性校验值
└─ VERSION                   # 0.3.0
```

- `models/`：`gnn_base_keep340`（迁移底座）+ `twostep_full` / `twostep_nocol` / `twostep_agnostic` 三个变体。
- `data/packages/`：AG-0043、AG-0078、AG-0325、AG-0505、SX-0332 五个公开方法包。
- `examples/`：A 迁移（348/85）、B 两步法（20/413），与 [`for test/`](<../for test/README.md>) 的 A/B 同源。
- `userdata/`：首次运行自动生成，是唯一可写目录（模型、运行记录、缓存、日志）。备份/迁移/重置只处理它。

`_internal/`、`models/`、`data/`、`third_party/` 是一个整体，**不要单独移动 exe**，也不要在这些目录里放自己的文件。

---

## 3. 完整性校验

发布包带 `SHA256SUMS.txt`（相对路径 + SHA256）。抽查：

```bat
certutil -hashfile RT-Predictor.exe SHA256
certutil -hashfile models\base\keep340_best.pt SHA256
```

批量校验可用 PowerShell：

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
  $h, $p = $_ -split '\s+', 2
  $a = (Get-FileHash -Algorithm SHA256 $p).Hash
  if ($a -ne $h) { "MISMATCH $p" }
}
```

没有输出即全部一致。模型侧的 `models/index.json` 也记录了 4 个权重的 SHA256，可与 `for train/pytorch/weights/` 对照。

---

## 4. 数据与再分发

- 内置方法包来自公开的 Agilent / SCIEX 数据；GNN 底座来自 GNN-RT 公开工作。
- 对外再分发前，请逐项确认 `THIRD_PARTY_NOTICES.md` 中的组件与权重许可；上游 GNN-RT、2-step 均为 **AGPL-3.0**。
- 整个目录约 **674 MB**；若上传 GitHub，请使用 Git LFS，不要把 `_internal/` 拆散提交。

---

## 5. 和 `for test/` 的关系

应用内置的“载入 AG-0505 示例”与 `for test/A-transfer_AG0505/`、`for test/B-twostep_AG0505/` 使用同一套数据；想按固定文件核对指标时，用 `for test/` 的 CSV，步骤与预期值见 [`for test/README.md`](<../for test/README.md>)。
