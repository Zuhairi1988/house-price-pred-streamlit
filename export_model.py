"""
Tukar model.pkl (Random Forest) kepada web/model.js supaya model boleh jalan
terus dalam browser (Vercel) tanpa Python.

Run:
    python export_model.py
"""
import json
import os

import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "web", "model.js")

search = joblib.load(os.path.join(HERE, "model.pkl"))
model = search.best_estimator_  # RandomForestRegressor

trees = []
for est in model.estimators_:
    t = est.tree_
    trees.append({
        "l": t.children_left.tolist(),
        "r": t.children_right.tolist(),
        "f": t.feature.tolist(),
        "t": [round(float(x), 4) for x in t.threshold],
        "v": [round(float(x), 2) for x in t.value[:, 0, 0]],
    })

data = {
    "type": type(model).__name__,
    "params": {k: str(v) for k, v in search.best_params_.items()},
    "features": list(model.feature_names_in_),  # susunan masa training
    "importances": [round(float(x), 4) for x in model.feature_importances_],
    "trees": trees,
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("window.MODEL = " + json.dumps(data, separators=(",", ":")) + ";\n")

print("Disimpan:", OUT)
print("Saiz    :", round(os.path.getsize(OUT) / 1024), "KB")
print("Ciri    :", data["features"])
