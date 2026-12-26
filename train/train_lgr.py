import json
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))   # 找得到上一層的 prepare.py

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

from prepare import MODEL_DIR, SEED, X_train, cv, evaluate_and_save, y_train


def _save_train_acc(model_key: str, train_acc: float) -> None:
    metrics_path = MODEL_DIR.parent / "outputs" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        data = {"models": []}

    models = data.setdefault("models", [])
    target = next((m for m in models if m.get("key") == model_key), None)
    if target is None:
        target = {"key": model_key}
        models.append(target)
    target["trainAcc"] = f"{train_acc:.3f}"
    metrics_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


pipe = Pipeline([
    ("sc", StandardScaler()),
    ("lr", LogisticRegression(solver="saga", l1_ratio=0.5, max_iter=10000)),
])
gs = GridSearchCV(
    pipe,
    {
        "lr__l1_ratio": [0, 0.5, 1],      # 0=L2 (Ridge), 0.5=Elastic Net, 1=L1 (LASSO)
        "lr__C": np.logspace(-3, 1, 9),
    },
    cv=cv,
    scoring="neg_log_loss",
    n_jobs=-1,
)

gs.fit(X_train, y_train)
print("best params:", gs.best_params_)
print("訓練集 CV log loss:", round(-gs.best_score_, 4))

train_acc = accuracy_score(y_train, gs.best_estimator_.predict(X_train))
print("訓練集 Acc:", round(train_acc, 4))
_save_train_acc("logistic_regression", train_acc)

# 三種正則化各自的最佳結果
res = pd.DataFrame(gs.cv_results_)
res["方法"] = res["param_lr__l1_ratio"].astype(float).map(
    {0.0: "L2 (Ridge)", 0.5: "Elastic Net", 1.0: "L1 (LASSO)"})
res["C"] = res["param_lr__C"].astype(float).round(4)
res["Log Loss"] = -res["mean_test_score"]
res["標準差"] = res["std_test_score"]
best_each = res.loc[res.groupby("方法")["Log Loss"].idxmin()].sort_values("Log Loss")
print(best_each[["方法", "C", "Log Loss", "標準差"]].round(4).to_string(index=False))

evaluate_and_save("lgr", gs.best_estimator_)
joblib.dump(gs.best_estimator_, MODEL_DIR / "lgr_model.joblib")