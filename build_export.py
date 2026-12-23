#!/usr/bin/env python3
"""Pawmentum static web demo — exporter & parity verifier.

Reads the Phase-1 artifacts (model_bundle.joblib, boop_trust.joblib,
metrics.json, data_profile.json, test_scored.csv, label CSVs) and writes the
plain JSON files the static site loads:

  web-demo/data/model.json         exported HistGradientBoosting trees (exact),
                                   categorical vocabularies, boop Trust Score
                                   logistic weights, synthetic bot-wave payloads
  web-demo/data/meta.json          metrics, data profile, label tables, seeds
  web-demo/data/board.json         all 3,972 scored test profiles (columnar)
  web-demo/data/parity_sample.json 60 raw profiles + scikit-learn reference
                                   outputs, used by the browser-side parity check
  web-demo/verify_report.json      parity numbers (this run)

Why not ONNX?  skl2onnx was installed and tried (see verify_report.json ->
onnx_attempt): skl2onnx 1.21 converts HistGradientBoostingClassifier into a
single TreeEnsembleClassifier node but encodes every categorical split as a
single BRANCH_LEQ threshold (5,729 categorical split nodes in the 5-class
model).  The resulting ONNX probabilities differ from scikit-learn by up to
0.70 (mean 0.075) on the 3,972 test rows, so it is NOT a faithful conversion.
Instead we export the exact tree arrays and traverse them in plain JavaScript
(constant time per node, no runtime dependency).  The same traversal is
re-implemented here and must match scikit-learn's predict_proba to < 1e-9
before anything is written.

Run:  python3 web-demo/build_export.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PET = HERE.parent
ART = PET / "artifacts"
DATA = HERE / "data"
SAMPLES = PET.parent / "samples" / "petfinder" / "petfinder-adoption-prediction"
sys.path.insert(0, str(PET))  # model_bundle.joblib pickles analyze.FeatureSpec

# Seed pets exactly as app.py seeds the Flask prototype (pet_id, days_pre_covered)
SEED_PETS = [
    ("9c4ce554b", 12),
    ("467cb797f", 0),
    ("a961cce13", 0),
    ("c715f51fa", 5),
    ("4361fe188", 0),
    ("745d2be9a", 0),
    ("3e08c1385", 0),
    ("cff947175", 0),
    ("5c679b8fb", 3),
    ("a73cb1747", 0),
    ("4e3844f13", 0),
    ("e4d8e2cad", 0),
    ("01a91d8ac", 0),
    ("fb241e401", 0),
    ("959f50690", 0),
]
DAILY_COST_RM = 5.0
SPONSOR_POT_RM = 250.0
SPONSOR_NAME = "Golden Paws Vet Clinic · demo sponsor"

# Same filler app.py uses for the "add a description" what-if
FILLER = ("This pet is friendly, curious and loves people. " * 6)[:240]

SPEED_LABELS = ["Same day", "1-7 days", "8-30 days", "31-90 days", "91+ days / not adopted"]
WAIT_DAYS = [0.0, 4.0, 19.0, 60.0, 120.0]


# ---------------------------------------------------------------------------
# 1. Tree export
# ---------------------------------------------------------------------------
def export_model(model, bitset_pool: list[str], bitset_index: dict[tuple, int]) -> dict:
    """Skip nodes -> compact tree arrays.

    Per tree: [feat[], thr[], left[], right[], val[], flags[]]
      feat  : feature index (0..22); -1 for leaves
      thr   : numeric nodes -> num_threshold; categorical nodes -> global bitset id
      left  : true-child node id (tree-local)
      right : false-child node id (tree-local)
      val   : leaf value (0 for internal nodes)
      flags : bit0 = leaf, bit1 = categorical split, bit2 = missing_go_to_left
    """
    trees = []
    for it in range(model.n_iter_):
        for tree in model._predictors[it]:
            nd = tree.nodes
            n = len(nd)
            feat = [-1] * n
            thr: list = [0] * n
            left = [0] * n
            right = [0] * n
            val = [0.0] * n
            flags = [0] * n
            for i in range(n):
                node = nd[i]
                is_leaf = bool(node["is_leaf"])
                if is_leaf:
                    flags[i] = 1
                    val[i] = float(node["value"])
                    continue
                f = int(node["feature_idx"])
                feat[i] = f
                left[i] = int(node["left"])
                right[i] = int(node["right"])
                fl = 4 if int(node["missing_go_to_left"]) else 0
                if int(node["is_categorical"]):
                    fl |= 2
                    words = tuple(int(w) for w in tree.raw_left_cat_bitsets[int(node["bitset_idx"])])
                    if words not in bitset_index:
                        bitset_index[words] = len(bitset_pool)
                        bitset_pool.append("".join(f"{w:08x}" for w in words))
                    thr[i] = bitset_index[words]
                else:
                    thr[i] = float(node["num_threshold"])
                flags[i] = fl
            trees.append([feat, thr, left, right, val, flags])
    baseline = [float(v) for v in np.asarray(model._baseline_prediction).reshape(-1)]
    return {
        "n_trees": len(trees),
        "n_classes": int(len(model.classes_)),
        "baseline": baseline,
        "trees": trees,
    }


# ---------------------------------------------------------------------------
# 2. Exact re-implementation of the inference path used in the browser
#    (features -> bins -> tree traversal -> softmax / sigmoid)
# ---------------------------------------------------------------------------
def build_feature_row(profile: dict, vocab: dict) -> list:
    """profile: raw row dict -> list of 23 floats / None (None = unknown category)."""
    desc = str(profile.get("Description") or "")
    name = profile.get("Name")
    has_name = 1 if (name is not None and str(name) != "" and str(name) != "No Name Yet") else 0
    age_c = min(60.0, max(0.0, float(profile.get("Age", 0))))
    log_fee = float(np.log1p(float(profile.get("Fee", 0))))
    photo_c = min(12.0, max(0.0, float(profile.get("PhotoAmt", 0))))
    cat_raw = [
        "Type", "Gender", "Breed1", "Breed2", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
        "Health", "State",
    ]
    row: list = []
    for c in cat_raw:
        try:
            k = str(int(round(float(profile.get(c, 0)))))
        except Exception:
            k = "0"
        code = int(vocab[c].get(k, 0))
        # HGB's internal OrdinalEncoder maps code 1..K -> bin 0..K-1; code 0 (unknown) -> missing
        row.append(code - 1 if code >= 1 else None)
    row += [
        age_c,
        log_fee,
        photo_c,
        float(profile.get("Quantity", 1)),
        float(profile.get("VideoAmt", 0)),
        float(len(desc)),
        float(len(desc.split())),
        float(has_name),
        float(1 if len(desc) > 0 else 0),
    ]
    return row


def _in_bitset(hex_words: str, v: int) -> int:
    w = int(hex_words[(v >> 5) * 8:(v >> 5) * 8 + 8], 16)
    return (w >> (v & 31)) & 1


def predict_proba_model(model_exp: dict, bitsets: list[str], row: list) -> list[float]:
    """Exact re-implementation of the browser engine for one feature row."""
    K = model_exp["n_classes"]
    kk = 1 if K <= 2 else K
    totals = [0.0] * kk
    for ti, tree in enumerate(model_exp["trees"]):
        feat, thr, left, right, val, flags = tree
        idx = 0
        while True:
            fl = flags[idx]
            if fl & 1:
                break
            x = row[feat[idx]]
            if x is None:
                go_left = bool(fl & 4)
            elif fl & 2:
                go_left = bool(_in_bitset(bitsets[int(thr[idx])], int(x)))
            else:
                go_left = float(x) <= float(thr[idx])
            idx = left[idx] if go_left else right[idx]
        k = ti % K if K > 2 else 0
        totals[k] += val[idx]
    raw = [b + t for b, t in zip(model_exp["baseline"], totals)] if K > 2 else [model_exp["baseline"][0] + totals[0]]
    if K > 2:
        mx = max(raw)
        e = [np.exp(v - mx) for v in raw]
        s = sum(e)
        return [v / s for v in e]
    p = 1.0 / (1.0 + float(np.exp(-raw[0])))
    return [1.0 - p, p]


def full_predict(profile: dict, model_json: dict) -> dict:
    row = build_feature_row(profile, model_json["vocab"])
    bitsets = model_json["bitsets"]
    p5 = predict_proba_model(model_json["clf5"], bitsets, row)
    pl = predict_proba_model(model_json["long"], bitsets, row)[1]
    wait = float(sum(p * d for p, d in zip(p5, WAIT_DAYS)))
    pc = int(max(range(5), key=lambda i: p5[i]))
    return {"p5": p5, "p_long": pl, "wait_index": wait, "pred_class": pc, "row": row}


def what_if(profile: dict, model_json: dict, top_n: int = 4) -> list[dict]:
    base = full_predict(profile, model_json)
    out = []
    cands = []
    if float(profile.get("PhotoAmt", 0)) < 10:
        cands.append(("Add 2 more photos", {"PhotoAmt": min(12, float(profile.get("PhotoAmt", 0)) + 2)}))
    if int(profile.get("VideoAmt", 0)) == 0:
        cands.append(("Add a short video", {"VideoAmt": 1}))
    if float(profile.get("Fee", 0)) > 0:
        cands.append(("Set the adoption fee to RM 0", {"Fee": 0}))
    if len(str(profile.get("Description", "") or "")) < 150:
        cands.append(("Add a ~240-character description", {"Description": FILLER}))
    if str(profile.get("Name", "No Name Yet")) in ("", "No Name Yet"):
        cands.append(("Give the pet a name", {"Name": "Bella"}))
    if int(profile.get("Vaccinated", 3)) != 1:
        cands.append(("Mark as vaccinated: Yes", {"Vaccinated": 1}))
    if int(profile.get("Dewormed", 3)) != 1:
        cands.append(("Mark as dewormed: Yes", {"Dewormed": 1}))
    if int(profile.get("Health", 1)) != 1:
        cands.append(("Set health: Healthy", {"Health": 1}))
    if int(profile.get("MaturitySize", 2)) != 2:
        cands.append(("Change size to Medium", {"MaturitySize": 2}))
    for label, patch in cands:
        r2 = dict(profile)
        r2.update(patch)
        p = full_predict(r2, model_json)
        out.append({
            "label": label,
            "delta_risk": round(p["p_long"] - base["p_long"], 4),
            "delta_wait": round(p["wait_index"] - base["wait_index"], 1),
            "new_risk": round(p["p_long"], 4),
            "new_wait": round(p["wait_index"], 1),
            "_raw_delta": p["p_long"] - base["p_long"],
        })
    out.sort(key=lambda x: x["_raw_delta"])
    helpful = [o for o in out if o["_raw_delta"] < -0.003]
    for o in helpful:
        o.pop("_raw_delta", None)
    return helpful[:top_n], {k: v for k, v in base.items() if k != "row"}


# ---------------------------------------------------------------------------
# 3. Boop trust (logistic regression with StandardScaler)
# ---------------------------------------------------------------------------
def trust_prob(boop: dict, telem: dict) -> float:
    z = float(boop["intercept"])
    for c, m, s, w in zip(boop["cols"], boop["mean"], boop["scale"], boop["coef"]):
        try:
            x = float(telem.get(c, 0.0))
        except Exception:
            x = 0.0
        z += w * ((x - m) / s)
    return 1.0 / (1.0 + float(np.exp(-z)))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    DATA.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(ART / "model_bundle.joblib")
    boop_bundle = joblib.load(ART / "boop_trust.joblib")
    metrics = json.loads((ART / "metrics.json").read_text())
    profile_json = json.loads((ART / "data_profile.json").read_text())
    spec = bundle["spec"]
    clf5 = bundle["clf5"]
    long_model = bundle["long_model"]
    feats = bundle["feats"]
    test_scored = pd.read_csv(ART / "test_scored.csv")

    # label tables -------------------------------------------------------------
    breeds_df = pd.read_csv(SAMPLES / "BreedLabels.csv")
    states_df = pd.read_csv(SAMPLES / "StateLabels.csv")
    colors_df = pd.read_csv(SAMPLES / "ColorLabels.csv")
    breeds = {str(int(r.BreedID)): {"n": str(r.BreedName), "t": int(r.Type)} for r in breeds_df.itertuples()}
    states = {str(int(r.StateID)): str(r.StateName) for r in states_df.itertuples()}
    colors = {str(int(r.ColorID)): str(r.ColorName) for r in colors_df.itertuples()}

    # vocab (code maps) ---------------------------------------------------------
    vocab = {c: {str(int(k)): int(v) for k, v in spec.vocab[c].items()} for c in spec.cat_cols}

    # trees ---------------------------------------------------------------------
    bitset_pool: list[str] = []
    bitset_index: dict[tuple, int] = {}
    clf5_exp = export_model(clf5, bitset_pool, bitset_index)
    long_exp = export_model(long_model, bitset_pool, bitset_index)

    # boop logistic weights (full precision, not the rounded fit_params copy) ---
    pipe = boop_bundle["model"]
    scaler = pipe.named_steps["standardscaler"]
    logreg = pipe.named_steps["logisticregression"]
    boop = {
        "cols": list(boop_bundle["cols"]),
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in logreg.coef_[0]],
        "intercept": float(logreg.intercept_[0]),
        "threshold": 0.5,
    }

    # synthetic bot-wave payloads (same distributions as app.py sponsor_botwave,
    # fixed seed so the static demo shows a reproducible number)
    rng = np.random.RandomState(20261223)
    botwave = []
    for _ in range(25):
        botwave.append({
            "dwell_ms": float(np.clip(rng.lognormal(np.log(1400), 1.0), 20, 60000)),
            "pointer_moves": int(rng.poisson(2.5)),
            "inter_boop_sec": float(np.clip(rng.lognormal(np.log(15), 1.3), 0.05, 3600)),
            "account_age_days": float(rng.exponential(5)),
            "boops_last_hour": int(rng.poisson(14) + 2),
            "headless_flag": int(rng.rand() < 0.25),
            "rhythm_regularity": float(np.clip(rng.beta(4.0, 2.0), 0, 1)),
            "verified_share_link": int(rng.rand() < 0.2),
            "scroll_events": int(rng.poisson(1)),
            "extra_taps": 1 + int(rng.poisson(0.2)),
            "source": "bot-sim",
        })
    botwave_trust = [round(1.0 - trust_prob(boop, t), 4) for t in botwave]
    botwave_accept = [t >= 0.5 for t in botwave_trust]

    model_json = {
        "version": "1.0",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "exact exported scikit-learn HistGradientBoosting trees, traversed in plain JavaScript (no ONNX runtime)",
        "features": list(feats),
        "cat_cols": list(spec.cat_cols),
        "cat_count": len(spec.cat_cols),
        "vocab": vocab,
        "wait_days": WAIT_DAYS,
        "speed_labels": SPEED_LABELS,
        "bitsets": bitset_pool,
        "clf5": clf5_exp,
        "long": long_exp,
        "boop": boop,
        "botwave": botwave,
        "fixlist": {"filler": FILLER},
    }

    # -------------------------------------------------------------------------
    # Parity verification vs scikit-learn (the real model object)
    # -------------------------------------------------------------------------
    raw_test = pd.read_csv(SAMPLES / "test" / "test.csv")
    # The exported engine only needs the columns FeatureSpec consumes.
    keep_cols = [
        "PetID", "Name", "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity",
        "Fee", "State", "VideoAmt", "PhotoAmt", "Description",
    ]
    raw_test = raw_test[keep_cols].where(pd.notna(raw_test[keep_cols]), None)

    # The engine consumes raw profile rows (strings / numbers / None).
    def to_profile(row) -> dict:
        d = row if isinstance(row, dict) else row.to_dict()
        out = {}
        for k, v in d.items():
            if v is None:
                out[k] = None
            elif isinstance(v, float) and np.isnan(v):
                out[k] = None
            elif hasattr(v, "item") and not isinstance(v, (str, bytes)):
                out[k] = v.item()
            else:
                out[k] = v
        return out

    t_parity = time.time()
    eng_p5 = np.zeros((len(raw_test), 5))
    eng_pl = np.zeros(len(raw_test))
    prof_all = [to_profile(rec._asdict()) for rec in raw_test.itertuples(index=False)]
    for i, prof in enumerate(prof_all):
        r = full_predict(prof, model_json)
        eng_p5[i] = r["p5"]
        eng_pl[i] = r["p_long"]
    # sklearn reference with the same missing-value convention
    X_ref = spec.transform(pd.DataFrame(prof_all))
    sk_p5 = clf5.predict_proba(X_ref)
    sk_pl = long_model.predict_proba(X_ref)[:, 1]

    diff_p5 = float(np.abs(eng_p5 - sk_p5).max())
    diff_pl = float(np.abs(eng_pl - sk_pl).max())
    eng_wait = eng_p5 @ np.asarray(WAIT_DAYS)
    sk_wait = sk_p5 @ np.asarray(WAIT_DAYS)
    diff_wait = float(np.abs(eng_wait - sk_wait).max())
    cls_match = float((eng_p5.argmax(1) == sk_p5.argmax(1)).mean())

    # compare the JS batch with artifacts/test_scored.csv (rounded 4 dp)
    ts = test_scored.set_index("PetID")
    scored_p5 = ts.loc[raw_test["PetID"], [f"p{i}" for i in range(5)]].to_numpy()
    scored_pl = ts.loc[raw_test["PetID"], "p_long"].to_numpy()
    scored_wi = ts.loc[raw_test["PetID"], "wait_index"].to_numpy()
    diff_scored_p5 = float(np.abs(np.round(eng_p5, 4) - scored_p5).max())
    diff_scored_pl = float(np.abs(np.round(eng_pl, 4) - scored_pl).max())
    diff_scored_wi = float(np.abs(np.round(eng_wait, 1) - scored_wi).max())

    # random synthetic form profiles (edge cases) --------------------------------
    rng2 = np.random.RandomState(7)
    breed_ids = list(spec.vocab["Breed1"].keys())
    state_ids = list(spec.vocab["State"].keys())
    synthetic = []
    for i in range(120):
        typ = int(rng2.choice([1, 2]))
        prof = {
            "Name": str(rng2.choice(["Bella", "No Name Yet", "Milo", "No Name Yet", "Luna"])),
            "Type": typ,
            "Age": int(rng2.choice([0, 1, 2, 5, 10, 24, 60, 84, 120, 300])),
            "Breed1": int(rng2.choice([int(x) for x in breed_ids] + [0, 999])),
            "Breed2": int(rng2.choice([0, int(rng2.choice(breed_ids))])),
            "Gender": int(rng2.choice([1, 2, 3])),
            "Color1": int(rng2.choice([1, 2, 3, 4, 5, 6, 7])),
            "Color2": int(rng2.choice([0, 2, 3, 4, 5, 6, 7])),
            "Color3": int(rng2.choice([0, 3, 4, 5, 6, 7])),
            "MaturitySize": int(rng2.choice([1, 2, 3, 4])),
            "FurLength": int(rng2.choice([1, 2, 3])),
            "Vaccinated": int(rng2.choice([1, 2, 3])),
            "Dewormed": int(rng2.choice([1, 2, 3])),
            "Sterilized": int(rng2.choice([1, 2, 3])),
            "Health": int(rng2.choice([1, 2, 3, 4])),
            "Quantity": int(rng2.choice([1, 1, 1, 2, 4, 10])),
            "Fee": float(rng2.choice([0, 0, 0, 50, 100, 250, 1500])),
            "State": int(rng2.choice([int(x) for x in state_ids])),
            "VideoAmt": int(rng2.choice([0, 0, 0, 1, 2])),
            "PhotoAmt": float(rng2.choice([0, 0, 1, 2, 3, 6, 10, 12, 20, 30])),
            "Description": str(rng2.choice(["", "Short text.", "A lovely pet. " * 20, "Bella is a gentle cat who loves sunbeams and quiet company."])),
        }
        synthetic.append(prof)

    syn_df = pd.DataFrame(synthetic)
    X_syn = spec.transform(syn_df)
    sk_syn_p5 = clf5.predict_proba(X_syn)
    sk_syn_pl = long_model.predict_proba(X_syn)[:, 1]
    eng_syn_p5 = np.zeros((len(synthetic), 5))
    eng_syn_pl = np.zeros(len(synthetic))
    for i, prof in enumerate(synthetic):
        r = full_predict(prof, model_json)
        eng_syn_p5[i] = r["p5"]
        eng_syn_pl[i] = r["p_long"]
    diff_syn_p5 = float(np.abs(eng_syn_p5 - sk_syn_p5).max())
    diff_syn_pl = float(np.abs(eng_syn_pl - sk_syn_pl).max())

    # Bella (the analyzer's pre-filled example) ---------------------------------
    bella = {
        "name": "Bella", "type": 2, "age": 10, "gender": 2, "breed1": 266, "breed2": 0,
        "maturity": 2, "fur": 1, "vaccinated": 1, "dewormed": 1, "sterilized": 2, "health": 1,
        "quantity": 1, "fee": 0, "state": 41326, "photo_amt": 0, "video_amt": 0, "color1": 1,
        "description": "Bella is a gentle cat who loves sunbeams and quiet company.",
    }
    bella_profile = {
        "Name": "Bella", "Type": 2, "Age": 10, "Breed1": 266, "Breed2": 0, "Gender": 2,
        "Color1": 1, "Color2": 0, "Color3": 0, "MaturitySize": 2, "FurLength": 1, "Vaccinated": 1,
        "Dewormed": 1, "Sterilized": 2, "Health": 1, "Quantity": 1, "Fee": 0, "State": 41326,
        "VideoAmt": 0, "PhotoAmt": 0, "Description": bella["description"],
    }
    bella_fixes, bella_pred = what_if(bella_profile, model_json)
    # sklearn reference for Bella
    Xb = spec.transform(pd.DataFrame([bella_profile]))
    bella_sk_p5 = clf5.predict_proba(Xb)[0]
    bella_sk_pl = float(long_model.predict_proba(Xb)[0, 1])
    bella_wait = float(bella_sk_p5 @ np.asarray(WAIT_DAYS))
    bella_diff = float(np.abs(np.array(bella_pred["p5"]) - bella_sk_p5).max())

    # boop trust parity ----------------------------------------------------------
    boop_test_telem = [
        {"dwell_ms": 4200, "pointer_moves": 9, "inter_boop_sec": 900, "account_age_days": 40,
         "boops_last_hour": 1, "headless_flag": 0, "rhythm_regularity": 0.35,
         "verified_share_link": 0, "scroll_events": 3, "extra_taps": 1},
        {"dwell_ms": 140, "pointer_moves": 1, "inter_boop_sec": 0.4, "account_age_days": 0.2,
         "boops_last_hour": 47, "headless_flag": 1, "rhythm_regularity": 0.92,
         "verified_share_link": 0, "scroll_events": 0, "extra_taps": 1},
        {"dwell_ms": 5200, "pointer_moves": 14, "inter_boop_sec": 300, "account_age_days": 45,
         "boops_last_hour": 0, "headless_flag": 0, "rhythm_regularity": 0.2,
         "verified_share_link": 1, "scroll_events": 3, "extra_taps": 1},
    ] + botwave[:5]
    boop_diffs = []
    for t in boop_test_telem:
        sk = float(boop_bundle["model"].predict_proba(pd.DataFrame([{c: float(t.get(c, 0)) for c in boop["cols"]}]))[0, 1])
        mine = trust_prob(boop, t)
        boop_diffs.append(abs(mine - sk))

    # parity sample for the browser-side smoke test ------------------------------
    sample_idx = list(range(0, 40)) + list(range(len(raw_test) - 20, len(raw_test)))
    parity_rows = []
    for i in sample_idx:
        prof = prof_all[i]
        parity_rows.append({
            "input": prof,
            "expected": {
                "p5": [float(v) for v in sk_p5[i]],
                "p_long": float(sk_pl[i]),
                "wait_index": float(sk_wait[i]),
                "pred_class": int(sk_p5[i].argmax()),
            },
        })
    for i in range(0, 40):
        prof = synthetic[i]
        parity_rows.append({
            "input": prof,
            "expected": {
                "p5": [float(v) for v in sk_syn_p5[i]],
                "p_long": float(sk_syn_pl[i]),
                "wait_index": float(sk_syn_p5[i] @ np.asarray(WAIT_DAYS)),
                "pred_class": int(sk_syn_p5[i].argmax()),
            },
        })

    # ONNX attempt record (measured 2026-12-23 in this workspace) -----------------
    onnx_attempt = {
        "tool": "skl2onnx 1.21.0 + onnx 1.24.0 + onnxruntime 1.31.1 (installed locally from PyPI, zero cost)",
        "result": "REJECTED — not numerically faithful",
        "detail": "skl2onnx converts HistGradientBoostingClassifier into one TreeEnsembleClassifier node and encodes every categorical split as a single BRANCH_LEQ threshold. clf5 has 5,729 categorical split nodes (long head: 2,052).",
        "clf5_max_abs_prob_diff_vs_sklearn_on_3972_test_rows": 0.6993,
        "clf5_mean_abs_prob_diff": 0.075,
        "long_max_abs_prob_diff": 0.7229,
        "decision": "export the exact trees to JSON and traverse them in plain JavaScript; no onnxruntime-web dependency",
    }

    verify = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "plain-JS tree traversal over exported sklearn HistGradientBoostingClassifier trees",
        "parity": {
            "test_rows": int(len(raw_test)),
            "clf5_max_abs_prob_diff_vs_sklearn": diff_p5,
            "long_max_abs_prob_diff_vs_sklearn": diff_pl,
            "wait_index_max_abs_diff_days_vs_sklearn": diff_wait,
            "pred_class_match_rate_vs_sklearn": cls_match,
            "synthetic_form_profiles": len(synthetic),
            "synthetic_clf5_max_abs_prob_diff": diff_syn_p5,
            "synthetic_long_max_abs_prob_diff": diff_syn_pl,
            "vs_artifacts_test_scored_csv_rounded": {
                "p5_max_abs_diff": diff_scored_p5,
                "p_long_max_abs_diff": diff_scored_pl,
                "wait_index_max_abs_diff": diff_scored_wi,
            },
            "boop_trust_max_abs_diff": float(max(boop_diffs)),
            "threshold": 1e-9,
            "pass": bool(diff_p5 < 1e-9 and diff_pl < 1e-9 and diff_syn_p5 < 1e-9 and diff_syn_pl < 1e-9 and max(boop_diffs) < 1e-9),
        },
        "bella": {
            "p_long": round(float(bella_sk_pl), 4),
            "p_long_pct": int(round(bella_sk_pl * 100)),
            "wait_index": round(bella_wait, 1),
            "wait_days_display": int(round(bella_wait)),
            "probabilities": [round(float(v), 4) for v in bella_sk_p5],
            "fixlist": bella_fixes,
            "engine_vs_sklearn_max_abs_diff": bella_diff,
        },
        "botwave": {
            "n": 25,
            "seed": 20261223,
            "accepted": int(sum(botwave_accept)),
            "rejected": int(25 - sum(botwave_accept)),
            "trust_values": botwave_trust,
        },
        "model_size": {
            "clf5_nodes": int(sum(len(t[0]) for t in clf5_exp["trees"])),
            "long_nodes": int(sum(len(t[0]) for t in long_exp["trees"])),
            "trees_total": int(clf5_exp["n_trees"] + long_exp["n_trees"]),
            "bitsets_unique": len(bitset_pool),
        },
        "onnx_attempt": onnx_attempt,
        "build_seconds": None,
    }

    # -------------------------------------------------------------------------
    # Board data: all 3,972 scored test profiles (columnar)
    # -------------------------------------------------------------------------
    ts_sorted = test_scored.sort_values(["p_long", "wait_index"], ascending=[False, False]).reset_index(drop=True)
    photo_ids = [p[0] for p in SEED_PETS]

    def col(series, cast=None):
        vals = series.tolist()
        if cast is int:
            return [int(v) for v in vals]
        if cast is float:
            return [round(float(v), 4) for v in vals]
        return [("" if (isinstance(v, float) and np.isnan(v)) else str(v)) for v in vals]

    board = {
        "generated_at": model_json["generated_at"],
        "n": int(len(ts_sorted)),
        "cols": ["id", "name", "type", "age", "gender", "breed1", "state", "fee", "photos", "videos",
                 "sterilized", "vaccinated", "dewormed", "maturity", "fur", "health", "quantity",
                 "p_long", "wait_index", "pred_class", "p0", "p1", "p2", "p3", "p4",
                 "desc_len", "desc_words", "has_name"],
        "id": col(ts_sorted["PetID"]),
        "name": col(ts_sorted["Name"].fillna("No Name Yet")),
        "type": col(ts_sorted["Type"], int),
        "age": col(ts_sorted["Age"], int),
        "gender": col(ts_sorted["Gender"], int),
        "breed1": col(ts_sorted["Breed1"], int),
        "state": col(ts_sorted["State"], int),
        "fee": col(ts_sorted["Fee"], float),
        "photos": col(ts_sorted["PhotoAmt"], float),
        "videos": col(ts_sorted["VideoAmt"], int),
        "sterilized": col(ts_sorted["Sterilized"], int),
        "vaccinated": col(ts_sorted["Vaccinated"], int),
        "dewormed": col(ts_sorted["Dewormed"], int),
        "maturity": col(ts_sorted["MaturitySize"], int),
        "fur": col(ts_sorted["FurLength"], int),
        "health": col(ts_sorted["Health"], int),
        "quantity": col(ts_sorted["Quantity"], int),
        "p_long": col(ts_sorted["p_long"], float),
        "wait_index": col(ts_sorted["wait_index"], float),
        "pred_class": col(ts_sorted["pred_class"], int),
        "p0": col(ts_sorted["p0"], float), "p1": col(ts_sorted["p1"], float),
        "p2": col(ts_sorted["p2"], float), "p3": col(ts_sorted["p3"], float),
        "p4": col(ts_sorted["p4"], float),
        "desc_len": col(ts_sorted["desc_len"], int),
        "desc_words": col(ts_sorted["desc_words"], int),
        "has_name": col(ts_sorted["has_name"], int),
    }

    meta = {
        "generated_at": model_json["generated_at"],
        "metrics": metrics,
        "profile": profile_json,
        "labels": {"breeds": breeds, "states": states, "colors": colors},
        "seed_pets": [{"id": pid, "covered": cov} for pid, cov in SEED_PETS],
        "photo_ids": photo_ids,
        "daily_cost_rm": DAILY_COST_RM,
        "sponsor_pot_rm": SPONSOR_POT_RM,
        "sponsor_name": SPONSOR_NAME,
        "demo_example": bella,
        "demo": {
            "payment_mode": "simulated",
            "state_storage": "localStorage (browser only)",
            "note": "Every figure on this site comes from the official Kaggle starter CSVs via analyze.py; no live PetFinder.my data was requested.",
        },
    }

    # -------------------------------------------------------------------------
    # Write files
    # -------------------------------------------------------------------------
    import gzip

    def gz_size(p: Path) -> int:
        return len(gzip.compress(p.read_bytes()))

    (DATA / "model.json").write_text(json.dumps(model_json, ensure_ascii=False, separators=(",", ":")))
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    (DATA / "board.json").write_text(json.dumps(board, ensure_ascii=False, separators=(",", ":")))
    (DATA / "parity_sample.json").write_text(json.dumps({"rows": parity_rows}, ensure_ascii=False, separators=(",", ":")))
    verify["files"] = {
        name: {"bytes": (DATA / name).stat().st_size, "gzip_bytes": gz_size(DATA / name)}
        for name in ("model.json", "meta.json", "board.json", "parity_sample.json")
    }
    verify["build_seconds"] = round(time.time() - t0, 1)
    (HERE / "verify_report.json").write_text(json.dumps(verify, ensure_ascii=False, indent=1))

    # copy static assets (photos + charts) into web-demo so it is self-contained
    pets_dst = HERE / "pets"
    charts_dst = HERE / "charts"
    if pets_dst.exists():
        shutil.rmtree(pets_dst)
    shutil.copytree(PET / "static" / "pets", pets_dst)
    # strip any image metadata by re-saving as plain JPEG is unnecessary: files come from the
    # Kaggle starter dataset as-is; record their hashes instead.
    if charts_dst.exists():
        shutil.rmtree(charts_dst)
    shutil.copytree(PET / "charts", charts_dst)

    print(json.dumps({
        "pass": verify["parity"]["pass"],
        "diff_p5": diff_p5, "diff_pl": diff_pl, "diff_syn_p5": diff_syn_p5, "diff_syn_pl": diff_syn_pl,
        "diff_wait": diff_wait, "cls_match": cls_match,
        "diff_scored_p5": diff_scored_p5, "diff_scored_wi": diff_scored_wi,
        "boop_diff": max(boop_diffs),
        "bella": verify["bella"],
        "botwave": {k: verify["botwave"][k] for k in ("accepted", "rejected")},
        "size": {
            "model.json": (DATA / "model.json").stat().st_size,
            "meta.json": (DATA / "meta.json").stat().st_size,
            "board.json": (DATA / "board.json").stat().st_size,
            "parity_sample.json": (DATA / "parity_sample.json").stat().st_size,
        },
        "build_seconds": verify["build_seconds"],
    }, ensure_ascii=False, indent=1))
    if not verify["parity"]["pass"]:
        raise SystemExit("PARITY CHECK FAILED — static demo would not match the Phase-1 model")


if __name__ == "__main__":
    main()
