import json
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))   # 找得到上一層的 prepare.py

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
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


gs = GridSearchCV(
    RandomForestClassifier(random_state=SEED, n_jobs=-1),
    {"n_estimators": [200, 400], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 3, 5]},
    cv=cv, scoring="neg_log_loss", n_jobs=-1)

gs.fit(X_train, y_train)
print("best params:", gs.best_params_)
print("訓練集 CV log loss:", round(-gs.best_score_, 4))

train_acc = accuracy_score(y_train, gs.best_estimator_.predict(X_train))
print("訓練集 Acc:", round(train_acc, 4))
_save_train_acc("random_forest", train_acc)

evaluate_and_save("rf", gs.best_estimator_)
joblib.dump(gs.best_estimator_, MODEL_DIR / "rf_model.joblib")