# TabPFN 期末阅读报告：复现说明

本目录是《TabPFN：一种可在一秒内求解小样本表格分类问题的 Transformer》期末阅读报告的配套材料，
包含详细版报告、复现实验代码、结果数据与配图。

## 目录结构

```text
TabPFN期末报告/
├── TabPFN期末报告_详细版.docx      # 报告正文（含附录）
├── README.md                       # 本文件
├── requirements.txt                # 依赖清单
├── Agent对话与工作流记录.md         # 协作过程与工作流说明
└── code/
    ├── experiment.py               # 复现与改进实验主程序
    ├── make_figures.py             # 由结果 CSV 生成三张配图
    ├── results_reproduce.csv       # 五种方法的 ROC AUC 与耗时
    ├── results_improved.csv        # 缺失指示位改进前后对照
    ├── fig_reproduce_auc.png       # 图 1
    ├── fig_tabpfn_time.png         # 图 2
    └── fig_improved.png            # 图 3
```

## 环境要求

- Python 3.9 或更高版本（本报告在 Python 3.13 上完成）
- 首次运行需要联网：下载 OpenML 数据集与 TabPFN 预训练权重
- 不要求 GPU；全部实验在 CPU 上完成，约需 10 分钟

## 三条命令

在本目录下依次执行：

```bash
python -m pip install -r requirements.txt
python code/experiment.py
python code/make_figures.py
```

三条命令分别完成：

1. **安装依赖**：numpy、pandas、scikit-learn、lightgbm、xgboost、tabpfn、matplotlib。
2. **复现实验**：读取 OpenML 与 scikit-learn 数据集，做 5 折分层交叉验证，
   对比 KNN / LogReg / LightGBM / XGBoost / TabPFN，并完成缺失指示位改进对照；
   结果写入 `code/results_reproduce.csv` 与 `code/results_improved.csv`。
3. **生成配图**：读取上述两个 CSV，输出 `code/` 下的三张 PNG。

脚本内部按自身所在目录定位输入输出，因此在任意工作目录下执行都可以，
结果统一写入 `code/`。

## 已知问题

- **依赖版本**：`tabpfn` 10.x 与 `scikit-learn` 1.10 接口不兼容，故 `requirements.txt`
  固定 `tabpfn==2.2.1` 与 `scikit-learn==1.5.2`。若环境中已有其他版本，建议新建虚拟环境。
- **网络**：无法直连 huggingface.co 或 OpenML 时，先设置代理再运行，例如
  `set HTTPS_PROXY=http://127.0.0.1:18081`（Windows）或
  `export HTTPS_PROXY=http://127.0.0.1:18081`（Linux / macOS）。
  脚本只使用 OpenML 中样本量较小的数据集，断网重试一般不影响已缓存的数据。
- **样本数保护**：`tabpfn` 在 CPU 上对超过 1 000 个样本的数据集默认拒绝运行。
  脚本已显式设置 `ignore_pretraining_limits=True` 以容纳 `kc2`（1 458 个样本），
  报告中已标注该数据集超出论文设定上限。
- **权重版本**：脚本使用的是 `tabpfn` 库默认的 v2 分类权重，与论文（ICLR 2023）的 v1
  权重不是同一模型。报告中已说明这一点，复现结论只用于核对趋势。
- **耗时口径**：`TabPFN_time_s` 记录的是每个数据集**最后一折**的拟合加预测耗时，
  不是 5 折平均，报告中已注明。

## 结果字段

`results_reproduce.csv`：

| 字段 | 含义 |
|---|---|
| `dataset` | 数据集名称 |
| `n_samples` / `n_features` | 样本数与特征数 |
| `KNN` / `LogReg` / `LightGBM` / `XGBoost` / `TabPFN` | 5 折交叉验证的 ROC AUC 均值 |
| `TabPFN_time_s` | 最后一折的拟合加预测耗时（秒，CPU） |

`results_improved.csv`：

| 字段 | 含义 |
|---|---|
| `TabPFN_raw` | 原始 TabPFN（缺失填零）的 ROC AUC |
| `TabPFN_improved` | 追加缺失指示位后的 ROC AUC |
| `delta` | 改进版减原始版 |
