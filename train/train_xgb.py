import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))   # 找得到上一層的 prepare.py

import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

from prepare import MODEL_DIR, SEED, X_train, cv, evaluate_and_save, y_train

gs = GridSearchCV(
    XGBClassifier(eval_metric="mlogloss", random_state=SEED),
    {"n_estimators": [200, 400], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
    cv=cv, scoring="neg_log_loss", n_jobs=-1)

gs.fit(X_train, y_train)
print("best params:", gs.best_params_)
print("訓練集 CV log loss:", round(-gs.best_score_, 4))

evaluate_and_save("xgb", gs.best_estimator_)
joblib.dump(gs.best_estimator_, MODEL_DIR / "xgb_model.joblib")
