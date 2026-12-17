# 在 IBM 量子硬件上运行 SpatiaQ

[English](README.md)

本项目用 6-qubit、one-hot QAOA 电路，在 IBM QPU 上精修空间转录组 spot 的皮层分层标签。每个 spot 对应一个小电路，其代价由分类器概率和邻近 spot 的标签共同决定。

参考实验包含 donor `H21.33.040` 的 8,360 个已标注 test spots（3 个 Section，`train50`，seed 42），在 `ibm_marrakesh` 上运行：每个 spot 64 shots，其中 800 个困难 spot 追加 192 shots。

## 结果

| 方法 | 准确率 | Macro-F1 |
|---|---|---|
| 经典分类器，无 QAOA | 0.738 | 0.685 |
| v12 精修（原流程） | 0.761 | 0.711 |
| 理想模拟器，相同 shots | 0.755 | 0.701 |
| **QPU，取观测到的最低能量标签** | **0.755** | **0.701** |
| QPU，质量不足时回退到分类器 | 0.742 | 0.687 |
| QPU，取出现最多的标签 | 0.342 | 0.310 |

**如何理解 QPU 结果。** 主要解码方式是在有效 shots 中，取至少出现过一次的最低代价标签。标签只有 6 个，而每个 spot 通常有 20 多个有效 shots，所以最优标签几乎总会出现：即使有效 shots 是均匀随机的，也约有 98.3% 的 spot 与理想标签一致。因此，与模拟器 100% 一致不能证明硬件保真度。取出现最多的标签是更严格的检验，其结果在不同作业之间差别很大，见 `reference_results/decoding_sensitivity.csv`。

## 安装

需要 Python 3.10 或更高版本。

```bash
bash setup_env.sh
source .venv/bin/activate
python -m pytest -q tests
```

## 快速开始

运行 6 个合成 spot，不需要 IBM 账号或数据：

```bash
python run_demo.py
```

在真机上运行同样的 6 个电路：

```bash
python save_ibm_credentials.py   # 输入你的 API key 和 instance CRN
python inspect_ibm_access.py     # 列出可用的 QPU
python run_demo.py --mode ibm --backend <backend_name>
```

凭据由 `qiskit-ibm-runtime` 保存在你的用户目录，不在本项目内。示例会在提交前检查剩余额度，并会消耗真实的 QPU 时间。

## 复现参考指标

这一步需要单独的数据包（电路输入和已记录的 counts），它不包含在代码仓库中。把数据包解压到项目根目录，使 `prepared/` 和 `results/` 与脚本并列，然后运行：

```bash
python evaluate_full.py
python decoding_sensitivity.py
```

不需要 IBM 账号。可将输出与 `reference_results/` 对比。

## 在 IBM QPU 上运行完整实验

参考实验共用 220 秒 QPU 时间。请在不含已记录 `results/ibm/` 文件的副本中运行，否则脚本会拒绝重复提交。

1. 准备输入：使用数据包中的 `prepared/`，或运行 `python prepare_full.py --v12-dir <path>`。后一种方式需要 3 个未包含的上游文件：`final_predictions.h5ad`、`qaoa_angles_train50.json` 和 `qubo_selection_train50.csv`。
2. 在本地验证全部电路：`python validate_full.py`
3. 对 `base_01`、`base_03`、`base_04a`、`base_04b` 依次提交，等作业完成后取回：

   ```bash
   python submit_ibm_batch.py --batch base_01 --backend <backend_name>
   python check_progress.py
   python retrieve_ibm_batch.py --batch base_01
   ```

4. 用 `python make_topup_manifest.py` 选出困难 spot，再以 `--batch topup` 按同样方式提交和取回。
5. 评估：`python evaluate_full.py`

缺少本地验证或剩余额度不足时，脚本不会提交。在 Slurm 集群上可使用 `*_slurm.sh`，请先替换 `YOUR_SLURM_ACCOUNT` 和分区，并创建 `logs/`。

`prepare_full.py` 只适用于这个 donor：Section 名称、预期 spot 数量和批次划分写在 `config.py` 和 `prepare_full.py` 中。

## 文件

| 文件 | 用途 |
|---|---|
| `run_demo.py` | 合成示例，可在本地或 IBM 运行 |
| `qaoa_problem.py`、`qaoa_circuit.py` | 代价构建、电路和解码 |
| `prepare_full.py`、`validate_full.py` | 生成并检查电路输入 |
| `submit_ibm_batch.py`、`retrieve_ibm_batch.py`、`check_progress.py` | 管理 IBM 作业 |
| `make_topup_manifest.py` | 选择需要追加 shots 的 spot |
| `evaluate_full.py`、`decoding_sensitivity.py` | 计算指标和比较解码方式 |
| `reference_results/` | 参考实验的汇总指标 |
