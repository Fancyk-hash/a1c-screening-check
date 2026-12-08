"""Train the A1C screening model on NHANES 2011-2018 and save it as model.json.

Run once (locally or in Colab): python train_model.py
The app (app.py) only needs model.json. If model.json is missing, the app runs this training itself on first start.
"""
import io, json, os
from pathlib import Path
import numpy as np, pandas as pd, requests
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

CYCLES = {"G": (2011, "2011-2012"), "H": (2013, "2013-2014"), "I": (2015, "2015-2016"), "J": (2017, "2017-2018")}
FILES = ["DEMO", "GHB", "DIQ", "BMX", "BPQ", "SMQ", "MCQ", "PAQ", "HIQ", "HUQ", "RHQ"]
RACE = {1: "MexicanAm", 2: "OtherHisp", 4: "Black", 6: "Asian", 7: "OtherRace"}
FEATURES = ["Age", "Male", "BMI", "HighBP_told", "HighChol_told", "Smoker", "Stroke", "HeartDisease", "Active",
            "GenHealth", "Insured", "Education", "IncomeRatio"] + [f"Race_{v}" for v in RACE.values()] + ["FamHistDiab", "GestDiab"]
DATA = Path(os.environ.get("NHANES_DATA", "nhanes_cache"))


def load(f, s):
    DATA.mkdir(exist_ok=True)
    name = f"{f}_{s}"; csv = DATA / f"{name}.csv"
    if csv.exists():
        return pd.read_csv(csv)
    yr, folder = CYCLES[s]
    for u in [f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{name}.xpt",
              f"https://wwwn.cdc.gov/Nchs/Nhanes/{folder}/{name}.XPT"]:
        try:
            r = requests.get(u, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200 and r.content[:6] == b"HEADER":
                d = pd.read_sas(io.BytesIO(r.content), format="xport"); d.to_csv(csv, index=False); return d
        except Exception:
            pass
    return pd.DataFrame({"SEQN": []})


def build():
    frames = []
    for s in CYCLES:
        d = load("DEMO", s)
        for f in FILES[1:]:
            e = load(f, s)
            if len(e):
                d = d.merge(e.drop(columns=[c for c in e.columns if c in d.columns and c != "SEQN"]), on="SEQN", how="left")
        d["cycle"] = s; frames.append(d)
    nh = pd.concat(frames, ignore_index=True)
    col = lambda v: nh[v] if v in nh.columns else pd.Series(np.nan, index=nh.index)
    yn = lambda v: col(v).map({1: 1.0, 2: 0.0})
    keep = (col("RIDAGEYR") >= 18) & (col("RIDEXPRG") != 1) & col("DIQ010").isin([2, 3]) & col("LBXGH").notna()
    X = pd.DataFrame(index=nh.index)
    X["Age"] = col("RIDAGEYR"); X["Male"] = (col("RIAGENDR") == 1).astype(float); X["BMI"] = col("BMXBMI")
    X["HighBP_told"] = yn("BPQ020"); X["HighChol_told"] = yn("BPQ080"); X["Smoker"] = yn("SMQ020"); X["Stroke"] = yn("MCQ160F")
    X["HeartDisease"] = pd.concat([yn("MCQ160C"), yn("MCQ160E")], axis=1).max(axis=1)
    X["Active"] = pd.concat([yn("PAQ650"), yn("PAQ665"), yn("PAQ635")], axis=1).max(axis=1)
    X["GenHealth"] = col("HUQ010").where(col("HUQ010") <= 5); X["Insured"] = yn("HIQ011")
    X["Education"] = col("DMDEDUC2").where(col("DMDEDUC2") <= 5); X["IncomeRatio"] = col("INDFMPIR")
    race = col("RIDRETH3")
    for k, nm in RACE.items():
        X[f"Race_{nm}"] = (race == k).astype(float).where(race.notna())
    X["FamHistDiab"] = yn("MCQ300C")
    X["GestDiab"] = np.where(X["Male"] == 1, 0.0, yn("RHQ162").fillna(0))
    y = (col("LBXGH") >= 5.7).astype(int)
    return X[keep][FEATURES], y[keep].values, col("WTMEC2YR")[keep].fillna(0).values, nh.loc[keep, "cycle"].values


def fit(X, y, w):
    imp = SimpleImputer(strategy="median").fit(X)
    sc = StandardScaler().fit(imp.transform(X))
    lr = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(imp.transform(X)), y, sample_weight=w)
    return imp, sc, lr


def predict(model, X):
    Z = (np.where(np.isnan(X), model["medians"], X) - model["mean"]) / model["scale"]
    return 1 / (1 + np.exp(-(model["intercept"] + Z @ model["coef"])))


def train(path="model.json"):
    X, y, w, cyc = build()
    tr, te = np.isin(cyc, ["G", "H", "I"]), cyc == "J"
    # 1) validate: train 2011-2016, test 2017-2018
    imp, sc, lr = fit(X[tr], y[tr], w[tr] / 3)
    pv = lr.predict_proba(sc.transform(imp.transform(X[te])))[:, 1]
    auc = roc_auc_score(y[te], pv, sample_weight=w[te])
    tiers = {}
    for lo, hi, nm in [(0, 0.25, "low"), (0.25, 0.5, "moderate"), (0.5, 1.01, "high")]:
        m = (pv >= lo) & (pv < hi)
        tiers[nm] = {"share": float(w[te][m].sum() / w[te].sum()), "observed": float(np.average(y[te][m], weights=w[te][m])) if m.any() else None}
    # 2) final model: all four cycles
    wall = np.where(np.isin(cyc, ["G", "H", "I", "J"]), w / 4, 0)
    imp, sc, lr = fit(X, y, wall)
    model = {"features": FEATURES, "medians": imp.statistics_.tolist(), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
             "validation": {"train": "NHANES 2011-2016", "test": "NHANES 2017-2018", "n_test": int(te.sum()), "roc_auc": float(auc),
                            "prevalence": float(np.average(y[te], weights=w[te])), "tiers": tiers},
             "trained_on": "NHANES 2011-2018, adults 18+ without diagnosed diabetes, target A1C >= 5.7%", "n_train": int(len(y))}
    Path(path).write_text(json.dumps(model, indent=1))
    print(f"Saved {path}. Validation ROC-AUC (2017-2018): {auc:.3f}; trained on {len(y):,} adults.")
    return model


if __name__ == "__main__":
    train()
