import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))   # 找得到上一層的 prepare.py

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from prepare import MODEL_DIR, SEED, X_train, cv, evaluate_and_save, y_train

gs = GridSearchCV(
    RandomForestClassifier(random_state=SEED, n_jobs=-1),
    {"n_estimators": [200, 400], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 3, 5]},
    cv=cv, scoring="neg_log_loss", n_jobs=-1)

gs.fit(X_train, y_train)
print("best params:", gs.best_params_)
print("訓練集 CV log loss:", round(-gs.best_score_, 4))

evaluate_and_save("rf", gs.best_estimator_)
joblib.dump(gs.best_estimator_, MODEL_DIR / "rf_model.joblib")
