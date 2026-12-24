# -*- coding: utf-8 -*-
"""
TabPFN 论文复现 + 自改进小实验
论文: TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second (ICLR 2023)

复现部分:
  在 OpenML-CC18 风格的小样本数值数据集上, 对比 KNN / LogReg / LightGBM / XGBoost / TabPFN
  的 ROC AUC, 复现论文 "小数据集上 TabPFN 与调优 GBDT 相当、推理只需一秒" 的结论。

自改进部分(针对论文不足: 缺失值被简单填 0, 模型对缺失值处理粗糙):
  改进方案 A: 原始 TabPFN(论文做法, 缺失填 0)
  改进方案 B: 缺失值用训练集中位数填补 + 为每个数值特征追加一个"是否缺失"指示位
              (missingness indicator), 让模型显式感知缺失模式。
  在含缺失值的数据集上对比两者 ROC AUC。
"""

import time
import warnings
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from tabpfn import TabPFNClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")
OUT_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# 1. 数据集选取 (论文 OpenML-CC18 / AutoML Benchmark 中的小样本数值数据集)
#    前 6 个为无缺失纯数值数据集, 后 2 个用于缺失值改进实验。
# ----------------------------------------------------------------------------
DATASETS = [
    # name, openml_id(None 表示本地自带), 缺失值改进实验?
    ("diabetes",          37,    False),
    ("wine",             187,   False),
    ("kc2",             1049,  False),
    ("breast_cancer",   None,   False),
    ("colic",             27,    True),
]

FEATURE_LIMIT = 100  # 论文限定最多 100 个特征


def load_dataset(name, oid):
    if oid is None:
        d = load_breast_cancer()
        return d.data.astype(float), d.target
    ds = fetch_openml(data_id=oid, as_frame=True, parser="auto")
    X, y = ds.data, ds.target
    # 非数值列按序数编码, 转为数值矩阵(保留全部信息)
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    X = X.to_numpy(dtype=float)
    if X.shape[1] > FEATURE_LIMIT:
        X = X[:, :FEATURE_LIMIT]
    le = LabelEncoder()
    y = le.fit_transform(y.astype(str))
    return X, y


def prepare_baseline(Xtr, Xte):
    """基线模型(除 TabPFN)使用: 中位数填补 + 标准化。"""
    imp = SimpleImputer(strategy="median")
    Xtr_i = imp.fit_transform(Xtr)
    Xte_i = imp.transform(Xte)
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr_i)
    Xte_s = sc.transform(Xte_i)
    return Xtr_s, Xte_s


def tabpfn_raw(Xtr, Xte):
    """论文原始做法: 缺失值填 0 (TabPFNClassifier 内部默认处理)。"""
    return Xtr, Xte


def tabpfn_improved(Xtr, Xte):
    """
    自改进方案(仅一个变量, 与论文做法对照):
      保持与论文一致的填 0 填补; 在此基础上, 为每个特征追加一个 0/1 缺失指示位,
      让模型显式感知该特征是否缺失(缺失本身可能携带信息)。
    """
    Xtr0 = np.nan_to_num(Xtr, nan=0.0)
    Xte0 = np.nan_to_num(Xte, nan=0.0)
    miss_tr = np.isnan(Xtr).astype(float)
    miss_te = np.isnan(Xte).astype(float)
    return np.hstack([Xtr0, miss_tr]), np.hstack([Xte0, miss_te])


def auc_binary(y, prob):
    if len(np.unique(y)) < 2:
        return np.nan
    if prob.shape[1] == 2:
        return roc_auc_score(y, prob[:, 1])
    return roc_auc_score(y, prob, multi_class="ovr")


def evaluate():
    rows = []
    improved_rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, oid, is_missing_exp in DATASETS:
        print(f"=== {name} ===", flush=True)
        X, y = load_dataset(name, oid)
        n, d = X.shape
        fold_auc = {"KNN": [], "LogReg": [], "LightGBM": [], "XGBoost": [], "TabPFN": []}
        fold_imp = {"TabPFN_raw": [], "TabPFN_improved": []}

        for tr, te in skf.split(X, y):
            Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

            # --- 基线 ---
            Xtr_s, Xte_s = prepare_baseline(Xtr, Xte)
            knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr_s, ytr)
            fold_auc["KNN"].append(auc_binary(yte, knn.predict_proba(Xte_s)))
            lr = LogisticRegression(max_iter=1000).fit(Xtr_s, ytr)
            fold_auc["LogReg"].append(auc_binary(yte, lr.predict_proba(Xte_s)))
            lgb = LGBMClassifier(n_estimators=200, verbose=-1, random_state=42).fit(Xtr_s, ytr)
            fold_auc["LightGBM"].append(auc_binary(yte, lgb.predict_proba(Xte_s)))
            xgb = XGBClassifier(n_estimators=200, use_label_encoder=False,
                                eval_metric="logloss", random_state=42).fit(Xtr_s, ytr)
            fold_auc["XGBoost"].append(auc_binary(yte, xgb.predict_proba(Xte_s)))

            # --- TabPFN 原始 ---
            t0 = time.time()
            tp = TabPFNClassifier(random_state=42, ignore_pretraining_limits=True)
            Xtr_r, Xte_r = tabpfn_raw(Xtr, Xte)
            tp.fit(Xtr_r, ytr)
            prob = tp.predict_proba(Xte_r)
            tp_time = time.time() - t0
            fold_auc["TabPFN"].append(auc_binary(yte, prob))

            # --- 自改进版本(仅在含缺失数据集上完整记录) ---
            if is_missing_exp:
                Xtr_m, Xte_m = tabpfn_improved(Xtr, Xte)
                tp2 = TabPFNClassifier(random_state=42, ignore_pretraining_limits=True)
                tp2.fit(Xtr_m, ytr)
                prob2 = tp2.predict_proba(Xte_m)
                fold_imp["TabPFN_raw"].append(fold_auc["TabPFN"][-1])
                fold_imp["TabPFN_improved"].append(auc_binary(yte, prob2))

        row = {"dataset": name, "n_samples": n, "n_features": d}
        for k, v in fold_auc.items():
            row[k] = np.nanmean(v)
        row["TabPFN_time_s"] = tp_time
        rows.append(row)

        if is_missing_exp:
            irow = {"dataset": name}
            irow["TabPFN_raw"] = np.nanmean(fold_imp["TabPFN_raw"])
            irow["TabPFN_improved"] = np.nanmean(fold_imp["TabPFN_improved"])
            irow["delta"] = irow["TabPFN_improved"] - irow["TabPFN_raw"]
            improved_rows.append(irow)
            print("  改进对比:", irow, flush=True)

    df = pd.DataFrame(rows)
    df_imp = pd.DataFrame(improved_rows)
    df.to_csv(OUT_DIR / "results_reproduce.csv", index=False, encoding="utf-8-sig")
    df_imp.to_csv(OUT_DIR / "results_improved.csv", index=False, encoding="utf-8-sig")
    print("\n=== 复现结果汇总 ===")
    print(df.round(4).to_string(index=False))
    print("\n=== 自改进结果 ===")
    print(df_imp.round(4).to_string(index=False))
    return df, df_imp


if __name__ == "__main__":
    evaluate()
