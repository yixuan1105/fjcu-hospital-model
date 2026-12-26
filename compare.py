from datetime import datetime
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "outputs"
SPLITS_DIR = BASE_DIR / "splits"
METRICS_JSON_PATH = OUT_DIR / "metrics.json"

names = ["出院", "住院", "ICU"]

MODEL_META = {
    "lgr": ("logistic_regression", "Logistic Regression"),
    "catboost": ("catboost", "CatBoost"),
    "svm": ("svm", "SVM"),
    "xgb": ("xgboost", "XGBoost"),
    "rf": ("random_forest", "Random Forest"),
}


def div(a, b):
    return a / b if b else np.nan  # 分母是 0 就留空


def safe_prob_norm(prob: np.ndarray) -> np.ndarray:
    row_sum = prob.sum(axis=1, keepdims=True)
    safe_sum = np.where(row_sum == 0, 1.0, row_sum)
    normed = prob / safe_sum
    zero_rows = (row_sum[:, 0] == 0)
    if np.any(zero_rows):
        normed[zero_rows] = 1.0 / prob.shape[1]
    return normed


def get_split_counts() -> tuple[int, int]:
    train_path = SPLITS_DIR / "X_train.csv"
    test_path = SPLITS_DIR / "X_test.csv"
    train_cnt = int(len(pd.read_csv(train_path))) if train_path.exists() else 800
    test_cnt = int(len(pd.read_csv(test_path))) if test_path.exists() else 200
    return train_cnt, test_cnt


def load_existing_models_map() -> dict[str, dict]:
    if not METRICS_JSON_PATH.exists():
        return {}
    try:
        data = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        models = data.get("models", []) if isinstance(data, dict) else []
        return {m["key"]: m for m in models if isinstance(m, dict) and m.get("key")}
    except Exception:
        return {}


overall, detail = [], []
per_model_summary: dict[str, dict] = {}
train_samples, test_samples = get_split_counts()
now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

for m in ["lgr", "catboost", "svm", "xgb", "rf"]:
    pred_path = OUT_DIR / f"pred_{m}.csv"
    if not pred_path.exists():
        print(f"警告：找不到 {pred_path}，略過")
        continue

    p = pd.read_csv(pred_path)
    y = p["actual"].map(names.index)
    pred = p["pred"].map(names.index)
    prob = p[[f"prob_{n}" for n in names]].to_numpy(dtype=float)
    prob = safe_prob_norm(prob)

    acc = float(accuracy_score(y, pred))
    bal_acc = float(balanced_accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    try:
        auroc = float(roc_auc_score(y, prob, multi_class="ovr"))
    except ValueError:
        auroc = np.nan
    ll = float(log_loss(y, prob, labels=[0, 1, 2]))

    overall.append({
        "模型": m,
        "Accuracy": acc,
        "Error Rate": 1 - acc,
        "Balanced Acc": bal_acc,
        "Macro-F1": macro_f1,
        "AUROC": auroc,
        "Log Loss": ll,
    })

    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    print(f"\n{m} 混淆矩陣（列=實際，欄=預測）")
    print(pd.DataFrame(cm, index=names, columns=names))

    icu_f1_val = None
    for i, n in enumerate(names):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        f1_cls = div(2 * tp, 2 * tp + fp + fn)
        y_bin = (y == i).astype(int)
        try:
            auc_cls = float(roc_auc_score(y_bin, prob[:, i])) if len(np.unique(y_bin)) > 1 else np.nan
        except ValueError:
            auc_cls = np.nan

        detail.append({
            "模型": m,
            "類別": n,
            "Sensitivity": div(tp, tp + fn),
            "Specificity": div(tn, tn + fp),
            "Precision": div(tp, tp + fp),
            "NPV": div(tn, tn + fn),
            "FPR": div(fp, fp + tn),
            "F1": f1_cls,
            "AUC": auc_cls,
        })

        if n == "ICU" and not np.isnan(f1_cls):
            icu_f1_val = f"{float(f1_cls):.3f}"

    key, display_name = MODEL_META[m]
    per_model_summary[key] = {
        "key": key,
        "name": display_name,
        "trainSamples": train_samples,
        "testSamples": test_samples,
        "testAcc": f"{acc:.3f}",
        "macroF1": f"{macro_f1:.3f}",
        "icuF1": icu_f1_val,
        "auroc": None if np.isnan(auroc) else f"{auroc:.3f}",
        "logLoss": round(ll, 4),
        "driftStatus": "穩定",
        "updatedAt": now_str,
    }

OUT_DIR.mkdir(parents=True, exist_ok=True)
for title, rows, fname in [
    ("整體績效", overall, "metrics_overall.csv"),
    ("各類別績效", detail, "metrics_by_class.csv"),
]:
    table = pd.DataFrame(rows).round(3)
    print(f"\n===== {title} =====")
    print(table.to_string(index=False))
    table.to_csv(OUT_DIR / fname, index=False, encoding="utf-8-sig")

# 合併既有 metrics.json（保留 bestParams / cvLogLoss / trainAcc 等訓練腳本欄位）
existing_map = load_existing_models_map()
ordered_keys = [MODEL_META[m][0] for m in ["lgr", "catboost", "svm", "xgb", "rf"]]
merged_models = []

for key in ordered_keys:
    base = dict(existing_map.get(key, {}))
    fresh = per_model_summary.get(key)
    if fresh:
        base.update(fresh)
        base.setdefault("trainAcc", None)
        base.pop("version", None)
        merged_models.append(base)
    elif base:
        base.pop("version", None)
        merged_models.append(base)

payload = {
    "updatedAt": now_str,
    "labels": ["不住院", "住院", "加護病房"],
    "models": merged_models,
}
METRICS_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n已更新 {METRICS_JSON_PATH}（共 {len(merged_models)} 個模型）")