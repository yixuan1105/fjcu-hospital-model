"""Demo 用：照模型判定抽 2 位 ICU、8 位住院、20 位出院（共 30 位），排序後存成 demo30.csv。
某一類人數不足時，缺額依序由住院、出院補上。
用的是交叉驗證結果（pred_*.csv），每一筆都是沒看過它的模型預測的。
要先跑過五支 train_xxx.py。"""
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).parent
OUT_DIR = FOLDER / "outputs"
SEED = 42
TOTAL = 30
models = ["lgr", "catboost", "svm", "xgb", "rf"]
names = ["出院", "住院", "ICU"]
want = {"ICU": 2, "住院": 8, "出院": 20}

for enc in ["utf-8-sig", "cp950", "big5"]:
    try:
        df = pd.read_csv(FOLDER / "dataset_20260918.csv", encoding=enc)
        break
    except UnicodeDecodeError:
        continue

preds = [pd.read_csv(OUT_DIR / f"pred_{m}.csv").set_index("row_id") for m in models]

rows = []
for i in df.index:
    votes = {n: sum(p.loc[i, "pred"] == n for p in preds) for n in names}
    avg = {n: sum(p.loc[i, f"prob_{n}"] for p in preds) / len(preds) for n in names}
    cls = max(names, key=lambda n: (votes[n], avg[n]))     # 平票看平均機率
    rows.append({"row_id": i, "判定": cls, "該類機率": round(avg[cls], 4),
                 **{f"{n}票": votes[n] for n in names},
                 **{f"{n}機率": round(avg[n], 4) for n in names}})
result = pd.DataFrame(rows)

picked = []
for cls, k in want.items():
    group = result[result["判定"] == cls]
    picked.append(group.sample(min(k, len(group)), random_state=SEED))
demo = pd.concat(picked)

# 補足 30 位（已抽過的不重複抽）
for cls in ["住院", "出院"]:
    short = TOTAL - len(demo)
    if short <= 0:
        break
    rest = result[(result["判定"] == cls) & ~result["row_id"].isin(demo["row_id"])]
    demo = pd.concat([demo, rest.sample(min(short, len(rest)), random_state=SEED)])

cols = ["name", "hsex", "age", "degree", "temperature", "pulse", "RR", "SBP", "DBP", "spo2", "CHIEF_COMPLAINT"]
demo = demo.join(df[cols], on="row_id").rename(columns={"CHIEF_COMPLAINT": "主訴"})
demo.insert(1, "name", demo.pop("name"))     # 姓名放在 row_id 後面

# 排序：ICU → 住院 → 出院；同類比該類機率（出院低的在前）
demo["_order"] = demo["判定"].map({"ICU": 0, "住院": 1, "出院": 2})
demo["_score"] = demo["該類機率"].where(demo["判定"] == "出院", -demo["該類機率"])
demo = demo.sort_values(["_order", "_score", "row_id"]).drop(columns=["_order", "_score"])
demo.insert(0, "順位", range(1, len(demo) + 1))
# 加上每個模型各自的判定與機率（接在最後面）
for m, p in zip(models, preds):
    one = p[["pred"] + [f"prob_{n}" for n in names]]
    one.columns = [f"{m}_判定"] + [f"{m}_{n}機率" for n in names]
    demo = demo.join(one, on="row_id")
demo.to_csv(OUT_DIR / "demo30.csv", index=False, encoding="utf-8-sig")

print("共", len(demo), "位")
print(demo["判定"].value_counts())
print(demo[["順位", "row_id", "name", "判定", "該類機率", "degree", "spo2"]].to_string(index=False))