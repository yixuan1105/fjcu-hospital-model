import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))   # 找得到上一層的 prepare.py

from catboost import CatBoostClassifier
from sklearn.model_selection import GridSearchCV

from prepare import MODEL_DIR, SEED, X_train, cv, evaluate_and_save, y_train

gs = GridSearchCV(
    CatBoostClassifier(loss_function="MultiClass", random_seed=SEED, verbose=0),
    {"iterations": [200, 400], "depth": [4, 6], "learning_rate": [0.03, 0.1]},
    cv=cv, scoring="neg_log_loss", n_jobs=-1)

gs.fit(X_train, y_train)
print("best params:", gs.best_params_)
print("訓練集 CV log loss:", round(-gs.best_score_, 4))

evaluate_and_save("catboost", gs.best_estimator_)
gs.best_estimator_.save_model(str(MODEL_DIR / "catboost_model.cbm"))
