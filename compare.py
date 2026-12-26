from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, roc_auc_score)

OUT_DIR = Path(__file__).parent / "outputs"
names = ["出院", "住院", "ICU"]

def div(a, b):
    return a / b if b else np.nan      # 分母是 0 就留空

overall, detail = [], []
for m in ["lgr", "catboost", "svm", "xgb", "rf"]:
    p = pd.read_csv(OUT_DIR / f"pred_{m}.csv")
    y = p["actual"].map(names.index)
    pred = p["pred"].map(names.index)
    prob = p[[f"prob_{n}" for n in names]].to_numpy()
    prob = prob / prob.sum(axis=1, keepdims=True)

    acc = accuracy_score(y, pred)
    overall.append({"模型": m, "Accuracy": acc, "Error Rate": 1 - acc,
                    "Balanced Acc": balanced_accuracy_score(y, pred),
                    "Macro-F1": f1_score(y, pred, average="macro"),
                    "AUROC": roc_auc_score(y, prob, multi_class="ovr"),
                    "Log Loss": log_loss(y, prob)})

    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    print(f"\n{m} 混淆矩陣（列=實際，欄=預測）")
    print(pd.DataFrame(cm, index=names, columns=names))

    for i, n in enumerate(names):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        detail.append({"模型": m, "類別": n,
                       "Sensitivity": div(tp, tp + fn),
                       "Specificity": div(tn, tn + fp),
                       "Precision": div(tp, tp + fp),
                       "NPV": div(tn, tn + fn),
                       "FPR": div(fp, fp + tn),
                       "F1": div(2 * tp, 2 * tp + fp + fn),
                       "AUC": roc_auc_score(y == i, prob[:, i])})

for title, rows, fname in [("整體績效", overall, "metrics_overall.csv"),
                           ("各類別績效", detail, "metrics_by_class.csv")]:
    table = pd.DataFrame(rows).round(3)
    print(f"\n===== {title} =====")
    print(table.to_string(index=False))
    table.to_csv(OUT_DIR / fname, index=False, encoding="utf-8-sig")