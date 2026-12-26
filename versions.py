"""把目前 outputs/ 的結果存成一個版本：python versions.py v1.0"""
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).parent
OUT = BASE / "outputs"
FILES = ["metrics.json"] + [f"pred_{m}.csv" for m in ["lgr", "catboost", "svm", "xgb", "rf"]]

if len(sys.argv) != 2:
    sys.exit("用法：python versions.py v1.0")
dest = OUT / "versions" / sys.argv[1]
if dest.exists():
    sys.exit(f"{dest.name} 已存在，請換版本號")
missing = [f for f in FILES if not (OUT / f).exists()]
if missing:
    sys.exit(f"缺少檔案：{missing}")

dest.mkdir(parents=True)
for f in FILES:
    shutil.copy2(OUT / f, dest / f)
shutil.copytree(BASE / "models", dest / "models")
print("已存版本", dest.name)
