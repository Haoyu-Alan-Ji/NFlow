# DSS-LVR BNN 的 MSI 作业

首次使用前，在本机设置环境变量 `NFLOW_MSI_USER`，或在仓库下的 `data/bnn/msi-user.txt` 中单独写一行 MSI 用户名（无域名）。前者优先。密码和 Duo 确认只在 OpenSSH 的登录提示中输入。PowerShell 的 `-MsiHost` 可单独指定登录目标。

本批运行号为 `bnn_20261222_28f932d_a`。在 Windows 双击 [MSI-status.cmd](MSI-status.cmd) 查询一次，按学校提示登录即可。它直接调用 OpenSSH，关窗不影响作业。也可以在允许本地脚本的 PowerShell 中从仓库根目录执行 `.\experiments\bnn\msi_bnn\MSI-status.ps1`，可选 `-RunId` 和 `-MsiHost`。

已经登录 MSI 时，在任意目录执行

```bash
python3 -B "$HOME/NFlow/msi_bnn/bnn_20261222_28f932d_a/nflow_bnn_status"
```

[只读监控](nflow_bnn_status)接受可选的位置参数指定运行号。它合并作业登记、逐分片队列、Slurm 账目和本批结果，展开合并的数组编号后只计一次。模型未通过验证集 A 的判定会保留结果行。计算故障单独显示，空队列不能说明完成。

## 已提交的生产作业

准备作业 `10853797`，最终 CPU 汇总作业 `10853825`。表内每个数组使用 ArrayJobID。主数组按下表分片，补算仅处理未通过文件核验的任务。每个原任务含首次运行在内至多三次。各阶段的校验作业在上一轮分片退出后核对全部结果，成功才允许下一阶段启动。正弦确认与乘积迁移从同一份锁定配置并行启动。

|阶段|主数组|一次补算|二次补算|校验|主分片数|主分片时限|
|---|---|---|---|---|---:|---:|
|MC 和基准|10853798|10853799|10853800|10853801|40|9 分钟|
|网络和预热|10853803|10853804|10853806|10853808|96|24 分钟|
|裁剪|10853809|10853810|10853811|10853812|72|33 分钟|
|门宽和 MC|10853813|10853814|10853815|10853816|96|33 分钟|
|正弦确认|10853817|10853818|10853819|10853820|40|33 分钟|
|乘积迁移|10853821|10853822|10853823|10853824|40|33 分钟|

短作业 `10852915` 独立完成。生产共 26 个作业号、584 个调度单元，包含 384 个主 GPU 分片、192 个补算分片、8 个 CPU 作业。每个 GPU 分片申请 msigpu 单张 A100、6 个 CPU、8 GiB 主机内存和 2 GiB 临时盘。开发并发最多 40，确认与迁移各 20。实测外推约 87.31 GPU 小时，主数组按时限全部用满为 180.8 GPU 小时，含两轮全额补算的时限上界为 512.6 GPU 小时。时间上界不含排队。为数据和恢复预留的估算为 407 GiB 和 65,272 个文件，按提交时额度核对。峰值显存按预热后最大保留量 7,058 MiB 计算。正式主机内存依据 Slurm 作业峰值 4,226,236 KiB 调整，原估计见 `resources.before-sacct.json`。

## 复核和取回

运行根目录是 `$HOME/NFlow/msi_bnn/bnn_20261222_28f932d_a`。`source.tar.gz` 含当次源码、变更状态、哈希清单和冻结方案。`environment.txt`、`activate.sh`、`site.json`、`budget.json` 和 `resources.json` 保存环境与预算。`jobs.json`、`dependencies.json` 和 `verification.json` 记录提交命令、资源与依赖核验。`logs/`、`issues/`、`verified/`、`manifests/` 分别对应日志、故障、核验与配方。项目账户由运行目录的 `site.json` 或 Slurm 默认账户确定。大文件 `fits/` 和 `prefix/` 链接到 `/projects/standard/$account/shared/$USER-NFlow-bnn_20261222_28f932d_a/`。

以下命令仅供核对已经提交的作业。`slurm` 模块也支持 `submit`，同一批重复调用会根据登记表核对。发生无法自动补齐的计算故障时先检查 `failed.json` 和监控给出的恢复命令。恢复不会改变训练种子或清除尝试记录。

```bash
root="$HOME/NFlow/msi_bnn/bnn_20261222_28f932d_a"
(cd "$root/src" && source "$root/activate.sh" && python -B -m experiments.bnn.msi_bnn.slurm --root "$root" verify)
```

只在状态显示“全部完成，可回传结果”后双击 [MSI-results.cmd](MSI-results.cmd)。也可从仓库根目录运行 `.\experiments\bnn\msi_bnn\MSI-results.ps1`。取回 `complete.json` 和 `compact.tar.gz` 后核对包及每个成员的 SHA-256，解至本机 `data/bnn/msi_bnn/returns/bnn_20261222_28f932d_a/compact/`。先查 `report.md`、`summary.csv`、`runs.csv`、`bootstrap.csv`、`paired.png` 和 `sparsity.png`。按 `merge.md` 对照当时的 main 再合并 `memory.md`，取回程序不会改写研究记忆或上传到 GitHub。
