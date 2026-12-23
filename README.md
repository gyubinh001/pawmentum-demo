# Pawmentum — static browser demo (Phase 2)

**Every pet is on a clock. Pawmentum makes the wait fundable.**

**Live demo:** https://gyubinh001.github.io/pawmentum-demo/


This folder is the **zero-cost, static-hostable build** of the Phase-1 Flask prototype
(`../app.py`). It keeps the same HTML/CSS design and the same six screens, but the
trained model runs **in the browser** — no server, no API, no GPU, no paid service.

> Hackathon: Kaggle **PetFinder.my · AI Fur Good** (deadline 2027-03-01 08:59 KST).
> Demo profiles & photos: PetFinder.my Adoption Prediction starter dataset (Kaggle).
> Payments, sponsors, boop pot: **simulated** and labelled so everywhere.
> No live PetFinder.my site was requested or scraped.

---

## Run locally (10 seconds)

```bash
cd pawmentum-demo
python3 -m http.server 8000
# open http://127.0.0.1:8000/
```

(Opening `index.html` via `file://` does not work: browsers block `fetch()` of the JSON
data on `file://`. The page shows a clear message telling you to run the one-liner above.)

## Screens (same flows as the Flask prototype)

| URL | What you see |
|---|---|
| `/` | Hero + stats + 3 steps + today's 3 longest clocks + who pays |
| `/analyze/` | Pre-filled "Bella" listing form → Wait Clock result (82% risk · 99 days · probability bars · **Fix List**) → **Start Bella's clock** |
| `/board/` | **The Wait List** — all 3,972 scored test profiles ranked by long-wait risk; All / Dogs / Cats, search, paging |
| `/pet/?id=<id>` (and clean `/pet/<id>` via `404.html` on GitHub Pages) | Wait Clock ring, **Cover 1 / 7 days (RM 5/day, simulated)**, **Boop — free**, **Try a bot-like boop**, share box, model breakdown, impact log |
| `/sponsor/` | Mock sponsor dashboard: Boop Pot (RM 250 → +RM 100), verified vs rejected boops, allocation table (`verified × (0.25 + risk)`), **Simulate 25 bot boops**, boop log |
| `/method/` | Model card: validation table, calibration, quintile lift, confusion matrix, importance, Pawpularity negative result, Trust Score, unit economics, data audit, **browser-engine parity** |

Demo state (covered days, boops, custom pets, pot) lives in **localStorage** only.
"Reset demo state" in the footer clears it.

---

## How the model runs in the browser (honest note)

**ONNX was tried and rejected — with numbers.**

1. `skl2onnx 1.21.0` + `onnx 1.24.0` (+ `onnxruntime 1.31.1`) were installed locally from
   PyPI (free) and the Phase-1 `HistGradientBoostingClassifier` models were converted.
2. The conversion "succeeded" (clf5 788 KB, long 270 KB, one `TreeEnsembleClassifier` node)
   but **it is not numerically faithful**: ONNX `TreeEnsembleClassifier` has no
   categorical-membership split, so skl2onnx encodes every categorical split as a single
   `BRANCH_LEQ` threshold. The 5-class model alone has **5,729** categorical split nodes
   (long head: 2,052). On the 3,972 test rows the ONNX probabilities differed from
   scikit-learn by up to **0.6993** (mean 0.075); the long-wait head by 0.7229.
3. So we rejected ONNX rather than publish an approximation, and instead export the
   **exact trees** to JSON and traverse them in plain JavaScript:

   - `data/model.json` — 466 trees (`clf5`: 69×5, `long`: 121), 28,394 nodes,
     2,296 unique categorical bitsets, categorical vocabularies, the Trust Score logistic
     weights, and 25 pre-generated synthetic bot-wave payloads (seed 20261223).
     0.9 MB raw / **~258 KB gzipped**.
   - `assets/app.js` re-implements the exact Phase-1 path: `FeatureSpec.transform`
     (derived features, vocab codes) → HGB's internal OrdinalEncoder bins (code 1..K → 0..K-1,
     code 0 = unknown → missing branch) → tree traversal with `raw_left_cat_bitsets` and
     `missing_go_to_left` → softmax (5-class) / sigmoid (long-wait) → Wait index.
   - The same traversal was re-implemented in Python (`build_export.py`) and checked
     against scikit-learn's real `predict_proba`:

     | Check | Result |
     |---|---:|
     | 3,972 test rows · 5-class probs · max abs diff | **6.1e-16** |
     | 3,972 test rows · long-wait head · max abs diff | 3.3e-16 |
     | Wait index · max abs diff (days) | 7.1e-14 |
     | Predicted class agreement | 100% |
     | 120 random form profiles (unknown breed, missing name, empty description, fee, …) | 3.3e-16 |
     | `artifacts/test_scored.csv` (4-dp rounded) | 0.0000 diff |
     | Boop Trust Score (logistic) · max abs diff | 5.6e-17 |
     | Browser JS engine (Playwright, 100 parity rows) | 4.4e-16 |

   Numbers are written to `verify_report.json` on every `build_export.py` run.
4. Runtime cost: one prediction ≈ 0.05 ms of JS; the whole site is static files.
   `runtime dependency = 0` (no CDN, no onnxruntime-web, no external font).

> `build_export.py` fails loudly if parity ever exceeds 1e-9.

---

## Files

```
web-demo/
  index.html               /            (home)
  analyze/index.html       /analyze/    (form + result view; 2-state SPA-in-page)
  board/index.html         /board/      (3,972 profiles, filters, search, paging)
  pet/index.html           /pet/?id=…   (Wait Clock, cover, boop, share)
  sponsor/index.html       /sponsor/    (mock sponsor dashboard)
  method/index.html        /method/     (model card + engine parity)
  404.html                 GitHub Pages fallback: /pet/<id> → /pet/?id=<id>
  .nojekyll                serve files as-is on GitHub Pages
  assets/style.css         Phase-1 stylesheet + mobile nav + responsive pass
  assets/app.js            engine + state + all page controllers (~1,000 lines, no build step)
  data/model.json          exported trees, vocab, bitsets, Trust Score, bot wave
  data/meta.json           metrics.json + data_profile.json + label tables + seeds
  data/board.json          3,972 scored test rows (columnar)
  data/parity_sample.json  100 raw profiles + sklearn reference outputs (smoke test only)
  pets/*.jpg               15 starter-dataset photos (same as Phase-1 static/pets)
  charts/*.png             all 10 Phase-1 charts
  shots/*.png              14 screenshots (desktop 1440×900 + mobile 390×844)
  build_export.py          artifacts → data/*.json + Python parity check
  verify_report.json       parity / sizes / ONNX-attempt record (written by build_export.py)
  README.md                this file
```

The automated Playwright smoke test (103/103 checks) and the local deployment notes
are kept with the project, not in this public demo folder.

## Rebuild / verify

`build_export.py` regenerates `data/*.json` and `verify_report.json` from the Phase-1
artifacts (pandas/numpy/scikit-learn/joblib). It fails loudly if parity ever exceeds 1e-9.

## What is simulated (labels in the UI)

- Cover-a-day checkout (RM 5/day), Cover 7 days, Boop Pot (RM 250, +RM 100), sponsor name
  ("Golden Paws Vet Clinic · demo sponsor"), Pawtner Pass — all **simulated**.
- The Trust Score is a logistic model trained on a **documented synthetic** bot-log
  generator (24,000 sessions, 18% bots; AUC 0.9275) — stated on the Method page.
- The bot wave replays 25 pre-generated synthetic bot telemetry payloads → all 25 rejected.
- The Wait List profiles are real unlabelled test-split rows from the Kaggle starter CSVs;
  the model has never seen their outcomes. Predictions are prioritisation signals, not promises.
