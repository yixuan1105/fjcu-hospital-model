"""共用：讀檔、切分、評估、存檔。五支模型都從這裡拿資料。"""
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

FOLDER = Path(__file__).parent          # 資料集放在程式旁邊
MODEL_DIR = FOLDER / "models"      # 模型檔
OUT_DIR = FOLDER / "outputs"       # 預測結果與 demo
SPLIT_DIR = FOLDER / "splits"       # 切分後的資料
MODEL_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
SPLIT_DIR.mkdir(exist_ok=True)
SEED = 42
names = ["出院", "住院", "ICU"]
features = ["hsex", "age", "degree", "temperature", "pulse", "RR", "SBP", "DBP", "spo2"]

for enc in ["utf-8-sig", "cp950", "big5"]:
    try:
        df = pd.read_csv(FOLDER / "dataset_20260918.csv", encoding=enc)
        break
    except UnicodeDecodeError:
        continue

if __name__ == "__main__":      # 只有單獨執行 prepare.py 才印
    print("encoding:", enc)
    print("Loaded:", df.shape)
    print("Columns:", list(df.columns))

X = df[features]
# NA = 不住院；有 1 筆寫成 WARD，統一轉大寫
y = df["admit_to"].fillna("NA").str.strip().str.upper().map({"NA": 0, "WARD": 1, "ICU": 2})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
# Demo 用：設定 TRAIN_N 可只用部分訓練資料，測試集不變
import os
if os.getenv("TRAIN_N"):
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train, train_size=int(os.getenv("TRAIN_N")),
        stratify=y_train, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

if __name__ == "__main__":      # 只有單獨執行 prepare.py 才印
    print(X.isna().sum())
    print(y.value_counts().sort_index())
    print("訓練集：", X_train.shape)
    print(y_train.value_counts().sort_index())
    print("測試集：", X_test.shape)
    print(y_test.value_counts().sort_index())

# 標準化：只用訓練集計算平均與標準差，再套用到測試集
scaler = StandardScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)
if __name__ == "__main__":      # 只有單獨執行 prepare.py 才印
    print(X_train_s.describe().round(2))

# 存成 csv
for fname, data in {"X_train": X_train, "X_test": X_test,
                    "X_train_s": X_train_s, "X_test_s": X_test_s,
                    "y_train": y_train, "y_test": y_test}.items():
    data.to_csv(SPLIT_DIR / f"{fname}.csv", index=False)


def show(title, true, prob):
    pred = prob.argmax(axis=1)
    print(f"\n===== {title} =====")
    print(f"Macro-F1={f1_score(true, pred, average='macro'):.3f}  "
          f"Balanced Acc={balanced_accuracy_score(true, pred):.3f}  "
          f"AUROC(OvR)={roc_auc_score(true, prob, multi_class='ovr'):.3f}  "
          f"Log Loss={log_loss(true, prob):.3f}")
    print(confusion_matrix(true, pred))
    print(classification_report(true, pred, target_names=names, digits=3, zero_division=0))


def evaluate_and_save(name, model):
    """model 是調好參的最佳模型。"""
    show(f"{name}：測試集", y_test, model.predict_proba(X_test))

    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    show(f"{name}：5 折交叉驗證", y, oof)

    pd.DataFrame({
        "row_id": X.index,
        "prob_出院": oof[:, 0].round(4),
        "prob_住院": oof[:, 1].round(4),
        "prob_ICU": oof[:, 2].round(4),
        "pred": [names[i] for i in oof.argmax(axis=1)],
        "actual": [names[i] for i in y],
    }).to_csv(OUT_DIR / f"pred_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"已存：pred_{name}.csv")
