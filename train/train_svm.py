import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))   # 找得到上一層的 prepare.py

import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

from prepare import MODEL_DIR, SEED, X_train, cv, evaluate_and_save, y_train

gs = GridSearchCV(
    make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]},
    cv=cv, scoring="neg_log_loss", n_jobs=-1)

gs.fit(X_train, y_train)
print("best params:", gs.best_params_)
print("訓練集 CV log loss:", round(-gs.best_score_, 4))

evaluate_and_save("svm", gs.best_estimator_)
best = gs.best_estimator_
joblib.dump({"scaler": best[0], "model": best[1]}, MODEL_DIR / "svm_model.joblib")
