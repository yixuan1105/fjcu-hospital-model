"""載入五個模型，輸入一位病人的資料，回傳預測結果。要先跑過五支 train_xxx.py。"""
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier

FOLDER = Path(__file__).parent
MODEL_DIR = FOLDER / "models"
names = ["出院", "住院", "ICU"]
features = ["hsex", "age", "degree", "temperature", "pulse", "RR", "SBP", "DBP", "spo2"]

# 模型只在啟動時載入一次
models = {m: joblib.load(MODEL_DIR / f"{m}_model.joblib") for m in ["lgr", "xgb", "rf"]}
models["catboost"] = CatBoostClassifier().load_model(str(MODEL_DIR / "catboost_model.cbm"))
svm = joblib.load(MODEL_DIR / "svm_model.joblib")


def predict(patient):
    """patient：dict，要包含 features 裡的 9 個欄位。"""
    missing = [f for f in features if patient.get(f) is None]
    if missing:
        raise ValueError(f"缺少欄位：{missing}")
    X = pd.DataFrame([patient])[features]     # 欄位順序要跟訓練時一樣

    probs = {name: model.predict_proba(X)[0] for name, model in models.items()}
    probs["svm"] = svm["model"].predict_proba(svm["scaler"].transform(X))[0]

    result = {"models": {}, "votes": {n: 0 for n in names}}
    for name, p in probs.items():
        pred = names[p.argmax()]
        result["models"][name] = {"pred": pred,
                                  **{n: round(float(v), 4) for n, v in zip(names, p)}}
        result["votes"][pred] += 1

    # 五個模型的平均機率
    result["average"] = {n: round(float(sum(p[i] for p in probs.values()) / len(probs)), 4)
                         for i, n in enumerate(names)}
    # 票數多的勝；平票再比五個模型的平均機率
    result["vote_result"] = max(names, key=lambda n: (result["votes"][n], result["average"][n]))
    return result


def rank(patients):
    """patients：list of dict（依到診時間放入），回傳排好的名單。"""
    results = [{**p, **predict(p)} for p in patients]

    def key(r):
        cls = r["vote_result"]
        prob = r["average"][cls]
        order = {"ICU": 0, "住院": 1, "出院": 2}[cls]      # 先比分類
        # 再比該類機率：ICU、住院高的在前；出院低的在前
        return (order, prob if cls == "出院" else -prob)

    return sorted(results, key=key)        # 完全同分時維持到診順序


if __name__ == "__main__":
    # 測試用的虛構病人
    base = {"hsex": 1, "age": 72, "degree": 3, "temperature": 37.2,
            "pulse": 104, "RR": 24, "SBP": 132, "DBP": 80, "spo2": 92}
    patients = [
        {**base, "id": "A", "age": 30, "pulse": 80, "RR": 18, "spo2": 98},
        {**base, "id": "B"},
        {**base, "id": "C", "degree": 1, "pulse": 130, "RR": 32, "SBP": 80, "DBP": 50, "spo2": 82},
    ]
    for r in rank(patients):
        cls = r["vote_result"]
        print(r["id"], cls, r["average"][cls], r["votes"])
