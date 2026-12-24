# -*- coding: utf-8 -*-
"""根据实验结果 CSV 生成报告配图。"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "results_reproduce.csv")
methods = ["KNN", "LogReg", "LightGBM", "XGBoost", "TabPFN"]
colors = ["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#e6550d"]

# 图1: 各数据集 ROC AUC 分组柱状图
fig, ax = plt.subplots(figsize=(9, 4.6))
x = np.arange(len(df))
w = 0.15
for i, m in enumerate(methods):
    ax.bar(x + (i - 2) * w, df[m], w, label=m, color=colors[i])
ax.set_xticks(x)
ax.set_xticklabels(df["dataset"])
ax.set_ylabel("ROC AUC (5 折交叉验证均值)")
ax.set_ylim(0.55, 1.02)
ax.set_title("五种方法在小样本表格数据集上的 ROC AUC 对比")
ax.legend(ncol=5, fontsize=8, loc="upper center")
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()
fig.savefig(BASE / "fig_reproduce_auc.png", dpi=160)
plt.close(fig)

# 图2: TabPFN 单数据集推理耗时(秒, CPU)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(df["dataset"], df["TabPFN_time_s"], color="#e6550d")
ax.set_ylabel("推理耗时 (秒, CPU)")
ax.set_title("TabPFN 在各数据集上的单次拟合+预测耗时")
ax.grid(axis="y", linestyle="--", alpha=0.4)
for i, v in enumerate(df["TabPFN_time_s"]):
    ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(BASE / "fig_tabpfn_time.png", dpi=160)
plt.close(fig)

# 图3: 改进点对比
dfi = pd.read_csv(BASE / "results_improved.csv")
fig, ax = plt.subplots(figsize=(5.6, 3.6))
xx = np.arange(len(dfi))
ax.bar(xx - 0.18, dfi["TabPFN_raw"], 0.36, label="原始 TabPFN", color="#9ecae1")
ax.bar(xx + 0.18, dfi["TabPFN_improved"], 0.36, label="加缺失指示位(改进)", color="#e6550d")
ax.set_xticks(xx)
ax.set_xticklabels(dfi["dataset"])
ax.set_ylabel("ROC AUC")
ax.set_ylim(0.85, 0.93)
ax.set_title("缺失指示位改进前后对比 (colic, 含 1927 个缺失值)")
ax.legend(fontsize=8)
ax.grid(axis="y", linestyle="--", alpha=0.4)
for i, (a, b) in enumerate(zip(dfi["TabPFN_raw"], dfi["TabPFN_improved"])):
    ax.text(i - 0.18, a + 0.002, f"{a:.4f}", ha="center", fontsize=8)
    ax.text(i + 0.18, b + 0.002, f"{b:.4f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(BASE / "fig_improved.png", dpi=160)
plt.close(fig)

print("figures saved")
