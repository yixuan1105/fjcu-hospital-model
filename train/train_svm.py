import json
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))   # 找得到上一層的 prepare.py

import joblib
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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
    make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]},
    cv=cv, scoring="neg_log_loss", n_jobs=-1)

gs.fit(X_train, y_train)
print("best params:", gs.best_params_)
print("訓練集 CV log loss:", round(-gs.best_score_, 4))

train_acc = accuracy_score(y_train, gs.best_estimator_.predict(X_train))
print("訓練集 Acc:", round(train_acc, 4))
_save_train_acc("svm", train_acc)

evaluate_and_save("svm", gs.best_estimator_)
best = gs.best_estimator_
joblib.dump({"scaler": best[0], "model": best[1]}, MODEL_DIR / "svm_model.joblib")