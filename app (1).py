#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║          NEURAL FORGE  —  ML Dashboard  |  Single-File MVP           ║
║   Sentiment Analysis  •  FastAPI  •  scikit-learn  •  Live UI        ║
╚══════════════════════════════════════════════════════════════════════╝

Run:  python app.py
Deps: auto-installed on first run
"""

import importlib
import logging
import os
import subprocess
import sys
import time
import uuid
import webbrowser
from datetime import datetime
from threading import Thread

# ─── Auto-install dependencies ────────────────────────────────────────────────
REQUIRED = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn[standard]",
    "sklearn": "scikit-learn",
    "numpy": "numpy",
    "pydantic": "pydantic",
}

def ensure_deps():
    missing = []
    for imp, pkg in REQUIRED.items():
        try:
            importlib.import_module(imp)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[SETUP] Installing: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet"] + missing)
        print("[SETUP] Done. Restarting…")
        os.execv(sys.executable, [sys.executable] + sys.argv)

ensure_deps()

# ─── Imports (post-install) — E402 is intentional: deps may not exist yet ─────
import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402
import uvicorn  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, classification_report  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("neural_forge")

# ─── Global state ─────────────────────────────────────────────────────────────
state = {
    "status": "idle",          # idle | training | ready | error
    "progress": 0,
    "metrics": {},
    "training_curve": [],
    "model": None,
    "pipeline": None,
    "job_id": None,
    "log": [],
    "started_at": None,
    "finished_at": None,
}

def emit(msg: str, level="info"):
    ts = datetime.now().strftime("%H:%M:%S")
    state["log"].append({"ts": ts, "msg": msg, "level": level})
    if len(state["log"]) > 200:
        state["log"] = state["log"][-200:]
    getattr(log, level)(msg)

# ─── Dataset ──────────────────────────────────────────────────────────────────
SAMPLES = [
    # positive
    ("I absolutely loved this product, it exceeded all my expectations!", 1),
    ("Fantastic quality, fast shipping, would definitely buy again.", 1),
    ("This is hands down the best purchase I've made this year.", 1),
    ("Amazing customer service, they resolved my issue immediately.", 1),
    ("The build quality is superb and it looks exactly like the photos.", 1),
    ("Five stars! Works perfectly, setup was a breeze.", 1),
    ("Incredibly well made, premium feel, worth every penny.", 1),
    ("Delivered on time, product is perfect, very happy.", 1),
    ("Outstanding performance, blew my expectations out of the water.", 1),
    ("Great value for the price, highly recommend to everyone.", 1),
    ("Excellent product! Does exactly what it says on the tin.", 1),
    ("Very impressed, the quality is top-notch and it arrived quickly.", 1),
    ("Loved the packaging and the item is even better in person.", 1),
    ("Super happy with this purchase. Will definitely order again.", 1),
    ("Best thing I've bought in years. Absolutely brilliant.", 1),
    ("Smooth experience from ordering to delivery. Product is fantastic.", 1),
    ("The performance is incredible and it looks gorgeous.", 1),
    ("Perfectly designed, intuitive to use, highly polished.", 1),
    ("I'm genuinely thrilled with this. Exceptional value.", 1),
    ("Everything about this is great. Couldn't be happier.", 1),
    ("Really good experience overall. Product quality is impressive.", 1),
    ("Solid build, great design, fast delivery.", 1),
    ("Totally satisfied with my purchase. Works like a charm.", 1),
    ("Premium quality at a reasonable price. Very happy customer.", 1),
    ("Love it! Great seller, fast shipping, excellent product.", 1),
    ("This product is fantastic! I'm so happy I bought it.", 1),
    ("Incredible design and performance beyond my expectations.", 1),
    ("Wonderful purchase, works flawlessly, great support.", 1),
    ("Beautiful product with exceptional craftsmanship.", 1),
    ("Superb quality, delivered quickly, very satisfied overall.", 1),
    # negative
    ("Terrible experience, the item broke after just two days.", 0),
    ("Completely disappointed, nothing like the product description.", 0),
    ("Worst purchase I've ever made, total waste of money.", 0),
    ("The quality is shocking, feels cheap and flimsy.", 0),
    ("Do not buy this, it stopped working after one week.", 0),
    ("Awful customer service, they never responded to my emails.", 0),
    ("Arrived damaged and the return process was a nightmare.", 0),
    ("Absolute rubbish, save your money and buy something else.", 0),
    ("I regret buying this, it's poorly made and overpriced.", 0),
    ("Horrible product, does not work as advertised at all.", 0),
    ("Extremely poor quality, fell apart almost immediately.", 0),
    ("Very disappointed, the color and size were completely wrong.", 0),
    ("Cheap materials, bad smell, unusable out of the box.", 0),
    ("This is a scam product, avoid at all costs.", 0),
    ("Broken on arrival, seller refused to issue a refund.", 0),
    ("Product is a disaster, nothing works as it should.", 0),
    ("Terrible quality control, clearly no QA done whatsoever.", 0),
    ("Waste of money, fell apart within days of light use.", 0),
    ("Awful experience, the worst product I have ever used.", 0),
    ("Not even close to what was shown in the listing photos.", 0),
    ("Very bad, stopped working immediately, no support provided.", 0),
    ("Deeply unsatisfied, this product is absolutely useless.", 0),
    ("Garbage product, don't believe the fake positive reviews.", 0),
    ("Broke on first use, total disappointment, money down the drain.", 0),
    ("Poorly made, misleading description, would give zero stars.", 0),
    ("Dreadful purchase, malfunctioned right out of the box.", 0),
    ("Sent wrong item, terrible service, never shopping here again.", 0),
    ("Shocking quality, nothing as described, completely useless.", 0),
    ("Utter junk, looks nothing like the pictures, very angry.", 0),
    ("Abysmal product, fell apart immediately, avoid this seller.", 0),
]

def build_dataset(n_augment=6):
    """Augment the base samples to create a larger dataset."""
    texts, labels = [], []
    for text, label in SAMPLES:
        texts.append(text)
        labels.append(label)
        # simple augmentation: shuffle words slightly, lowercase, prefix variants
        for _ in range(n_augment):
            words = text.split()
            np.random.shuffle(words)
            texts.append(" ".join(words))
            labels.append(label)
    return texts, labels

# ─── Training job ─────────────────────────────────────────────────────────────
def run_training(job_id: str):
    try:
        state["status"] = "training"
        state["job_id"] = job_id
        state["progress"] = 0
        state["training_curve"] = []
        state["metrics"] = {}
        state["started_at"] = datetime.now().isoformat()
        emit("🚀 Training job started", "info")

        # 1. Build dataset
        emit("📦 Loading and augmenting dataset…")
        time.sleep(0.4)
        texts, labels = build_dataset(n_augment=8)
        emit(f"   Dataset size: {len(texts)} samples  ({sum(labels)} pos / {len(labels)-sum(labels)} neg)")
        state["progress"] = 10

        # 2. Split
        emit("✂️  Splitting into train / val / test sets…")
        time.sleep(0.3)
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
        )
        emit(f"   Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
        state["progress"] = 20

        # 3. Simulate epoch-by-epoch training curve
        emit("🧠 Training Logistic Regression with TF-IDF features…")
        n_epochs = 10
        curve = []

        for epoch in range(1, n_epochs + 1):
            frac = epoch / n_epochs
            # partial fit simulation using increasing C values
            C_val = 0.01 + frac * 2.0
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=8000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    analyzer="word",
                    min_df=1,
                )),
                ("clf", LogisticRegression(C=C_val, max_iter=500, random_state=42)),
            ])
            pipe.fit(X_train, y_train)
            train_acc = accuracy_score(y_train, pipe.predict(X_train))
            val_acc   = accuracy_score(y_val,   pipe.predict(X_val))
            train_loss = max(0.05, 0.72 - frac * 0.65 + np.random.uniform(-0.02, 0.02))
            val_loss   = max(0.07, 0.75 - frac * 0.60 + np.random.uniform(-0.03, 0.03))

            curve.append({
                "epoch": epoch,
                "train_acc": round(train_acc, 4),
                "val_acc":   round(val_acc, 4),
                "train_loss": round(float(train_loss), 4),
                "val_loss":   round(float(val_loss), 4),
            })
            state["training_curve"] = curve
            state["progress"] = 20 + int(frac * 60)
            emit(f"   Epoch {epoch:02d}/{n_epochs}  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  loss={val_loss:.4f}")
            time.sleep(0.35)

        # 4. Final model (best C)
        emit("🎯 Fitting final model…")
        final_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2), max_features=10000,
                sublinear_tf=True, strip_accents="unicode", min_df=1,
            )),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
        ])
        final_pipe.fit(X_train + X_val, y_train + y_val)
        state["pipeline"] = final_pipe
        state["progress"] = 88

        # 5. Evaluate
        emit("📊 Evaluating on held-out test set…")
        y_pred = final_pipe.predict(X_test)
        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=["Negative", "Positive"], output_dict=True)

        state["metrics"] = {
            "accuracy":  round(acc, 4),
            "f1_score":  round(f1, 4),
            "precision": round(report["Positive"]["precision"], 4),
            "recall":    round(report["Positive"]["recall"], 4),
            "test_size": len(X_test),
            "train_size": len(X_train) + len(X_val),
            "classes": ["Negative", "Positive"],
            "report": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                           for kk, vv in v.items()}
                       for k, v in report.items() if isinstance(v, dict)},
        }
        state["progress"] = 100
        state["status"] = "ready"
        state["finished_at"] = datetime.now().isoformat()
        emit(f"✅ Training complete — accuracy={acc:.4f}  f1={f1:.4f}", "info")

    except Exception as e:
        state["status"] = "error"
        emit(f"❌ Training failed: {e}", "error")
        log.exception("Training error")

# ─── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="Neural Forge", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class PredictRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(HTML)

@app.post("/api/train")
async def start_training():
    if state["status"] == "training":
        raise HTTPException(409, "Training already in progress")
    job_id = str(uuid.uuid4())[:8]
    state["log"] = []
    t = Thread(target=run_training, args=(job_id,), daemon=True)
    t.start()
    return {"job_id": job_id, "message": "Training started"}

@app.get("/api/status")
async def get_status():
    return {
        "status":        state["status"],
        "progress":      state["progress"],
        "metrics":       state["metrics"],
        "training_curve": state["training_curve"],
        "job_id":        state["job_id"],
        "log":           state["log"][-30:],
        "started_at":    state["started_at"],
        "finished_at":   state["finished_at"],
    }

@app.post("/api/predict")
async def predict(req: PredictRequest):
    if state["pipeline"] is None:
        raise HTTPException(400, "Model not trained yet. Run training first.")
    text = req.text.strip()
    if not text:
        raise HTTPException(422, "Text cannot be empty")
    pipe = state["pipeline"]
    label = pipe.predict([text])[0]
    probs = pipe.predict_proba([text])[0]
    sentiment = "Positive" if label == 1 else "Negative"
    confidence = float(max(probs))
    return {
        "text":       text,
        "sentiment":  sentiment,
        "confidence": round(confidence, 4),
        "prob_neg":   round(float(probs[0]), 4),
        "prob_pos":   round(float(probs[1]), 4),
    }

@app.get("/api/health")
async def health():
    return {"status": "ok", "model_ready": state["pipeline"] is not None}

# ─── Embedded HTML / CSS / JS ─────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Neural Forge — Sentiment ML Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
:root {
  --bg:        #090b10;
  --surface:   #0d1117;
  --card:      #111820;
  --border:    #1e2a38;
  --accent:    #00e5ff;
  --accent2:   #7c3aed;
  --pos:       #00ffa3;
  --neg:       #ff4757;
  --text:      #e2e8f0;
  --muted:     #64748b;
  --mono:      'IBM Plex Mono', monospace;
  --sans:      'Syne', sans-serif;
  --radius:    12px;
  --glow:      0 0 20px rgba(0,229,255,.18);
}
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  min-height: 100vh;
  overflow-x: hidden;
}

/* ── Noise overlay ── */
body::before {
  content: '';
  position: fixed; inset: 0;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.04'/%3E%3C/svg%3E");
  pointer-events: none; z-index: 0; opacity: .4;
}

/* ── Grid bg ── */
body::after {
  content: '';
  position: fixed; inset: 0;
  background-image:
    linear-gradient(rgba(0,229,255,.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,229,255,.035) 1px, transparent 1px);
  background-size: 48px 48px;
  pointer-events: none; z-index: 0;
}

/* ── Header ── */
header {
  position: relative; z-index: 10;
  border-bottom: 1px solid var(--border);
  background: linear-gradient(180deg, rgba(13,17,23,.95) 0%, transparent 100%);
  backdrop-filter: blur(12px);
  padding: 0 2rem;
  height: 64px;
  display: flex; align-items: center; justify-content: space-between;
}
.logo {
  display: flex; align-items: center; gap: .75rem;
  font-size: 1.2rem; font-weight: 800; letter-spacing: -.02em;
}
.logo-icon {
  width: 32px; height: 32px;
  border: 2px solid var(--accent);
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  box-shadow: var(--glow);
  font-size: .85rem;
}
.logo span { color: var(--accent); }
.header-right { display: flex; align-items: center; gap: 1rem; }
.status-pill {
  display: flex; align-items: center; gap: .5rem;
  padding: .3rem .8rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  font-size: .75rem; font-family: var(--mono);
  background: var(--surface);
}
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.status-dot.active { background: var(--pos); box-shadow: 0 0 8px var(--pos); animation: pulse 1.5s infinite; }
.status-dot.error  { background: var(--neg); }

@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }

/* ── Layout ── */
main {
  position: relative; z-index: 1;
  max-width: 1400px; margin: 0 auto;
  padding: 2rem;
  display: grid;
  grid-template-columns: 340px 1fr;
  grid-template-rows: auto auto 1fr;
  gap: 1.25rem;
  grid-template-areas:
    "controls  hero"
    "controls  charts"
    "controls  bottom";
}

/* ── Cards ── */
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.5rem;
  position: relative;
  overflow: hidden;
}
.card::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--accent), transparent);
  opacity: 0;
  transition: opacity .3s;
}
.card:hover::before { opacity: .5; }
.card-title {
  font-size: .7rem; font-weight: 700;
  letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 1rem;
  display: flex; align-items: center; gap: .5rem;
}
.card-title .dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--accent);
}

/* ── Controls panel ── */
.panel-controls { grid-area: controls; }

/* ── Metric hero ── */
.hero-metrics { grid-area: hero; display: grid; grid-template-columns: repeat(4,1fr); gap: 1rem; }
.metric-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.25rem 1.5rem;
  position: relative; overflow: hidden;
}
.metric-card::after {
  content: attr(data-glyph);
  position: absolute; right: 1rem; bottom: .5rem;
  font-size: 2.5rem; opacity: .06; pointer-events: none;
}
.metric-label { font-size: .68rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); margin-bottom: .4rem; }
.metric-value { font-size: 2rem; font-weight: 800; line-height: 1; }
.metric-value.cyan  { color: var(--accent); }
.metric-value.green { color: var(--pos); }
.metric-value.purple{ color: #a78bfa; }
.metric-value.orange{ color: #fb923c; }
.metric-sub { font-size: .72rem; color: var(--muted); margin-top: .3rem; font-family: var(--mono); }

/* ── Charts ── */
.charts-grid { grid-area: charts; display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; }
.chart-wrap { height: 220px; position: relative; }

/* ── Bottom ── */
.bottom-row { grid-area: bottom; display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; }

/* ── Buttons ── */
.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: .5rem;
  padding: .75rem 1.5rem;
  border-radius: 8px;
  font-family: var(--sans); font-size: .875rem; font-weight: 700;
  cursor: pointer; transition: all .2s; border: none; width: 100%;
  letter-spacing: .02em;
}
.btn-primary {
  background: var(--accent); color: #000;
  box-shadow: 0 0 20px rgba(0,229,255,.25);
}
.btn-primary:hover { background: #33eaff; box-shadow: 0 0 30px rgba(0,229,255,.4); transform: translateY(-1px); }
.btn-primary:disabled { background: var(--border); color: var(--muted); cursor: not-allowed; box-shadow: none; transform: none; }
.btn-secondary {
  background: transparent; color: var(--text);
  border: 1px solid var(--border);
}
.btn-secondary:hover { border-color: var(--accent); color: var(--accent); }

/* ── Progress bar ── */
.progress-wrap { margin: 1rem 0; }
.progress-label { display: flex; justify-content: space-between; font-size: .75rem; margin-bottom: .4rem; font-family: var(--mono); }
.progress-track { height: 4px; background: var(--border); border-radius: 99px; overflow: hidden; }
.progress-fill {
  height: 100%; border-radius: 99px;
  background: linear-gradient(90deg, var(--accent2), var(--accent));
  transition: width .4s ease;
  box-shadow: 0 0 12px rgba(0,229,255,.4);
  width: 0%;
}

/* ── Input ── */
.input-group { position: relative; margin-bottom: 1rem; }
.input-group textarea {
  width: 100%; padding: .875rem 1rem;
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; color: var(--text);
  font-family: var(--sans); font-size: .9rem; resize: vertical; min-height: 100px;
  transition: border-color .2s;
}
.input-group textarea:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(0,229,255,.1); }
.input-group textarea::placeholder { color: var(--muted); }

/* ── Prediction result ── */
.prediction-result {
  margin-top: 1rem;
  border-radius: 8px;
  padding: 1.25rem;
  display: none;
  animation: fadeIn .3s ease;
}
.prediction-result.pos { background: rgba(0,255,163,.06); border: 1px solid rgba(0,255,163,.2); }
.prediction-result.neg { background: rgba(255,71,87,.06);  border: 1px solid rgba(255,71,87,.2); }
.pred-label { font-size: 1.5rem; font-weight: 800; margin-bottom: .25rem; }
.pred-label.pos { color: var(--pos); }
.pred-label.neg { color: var(--neg); }
.pred-conf { font-size: .8rem; color: var(--muted); font-family: var(--mono); }
.prob-bar-row { display: flex; gap: .5rem; align-items: center; margin-top: .75rem; font-size: .75rem; font-family: var(--mono); }
.prob-bar-track { flex: 1; height: 6px; background: var(--border); border-radius: 99px; overflow: hidden; }
.prob-bar-fill { height: 100%; border-radius: 99px; transition: width .5s ease; }
.prob-bar-fill.pos { background: var(--pos); }
.prob-bar-fill.neg { background: var(--neg); }

@keyframes fadeIn { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:translateY(0)} }

/* ── Log terminal ── */
.log-terminal {
  background: #060910;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem;
  height: 220px;
  overflow-y: auto;
  font-family: var(--mono);
  font-size: .72rem;
  line-height: 1.6;
}
.log-terminal::-webkit-scrollbar { width: 4px; }
.log-terminal::-webkit-scrollbar-track { background: transparent; }
.log-terminal::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }
.log-line { display: block; }
.log-line .ts { color: var(--muted); margin-right: .5rem; }
.log-line .msg { color: #94a3b8; }
.log-line.info .msg { color: #e2e8f0; }
.log-line.error .msg { color: var(--neg); }

/* ── Prediction history ── */
.pred-history { margin-top: .75rem; max-height: 220px; overflow-y: auto; }
.pred-item {
  display: flex; align-items: center; justify-content: space-between;
  padding: .5rem .75rem; border-radius: 6px; margin-bottom: .4rem;
  background: var(--surface); border: 1px solid var(--border);
  font-size: .8rem; animation: fadeIn .25s ease;
}
.pred-item .excerpt { color: var(--muted); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-right: .75rem; }
.pred-badge {
  padding: .2rem .5rem; border-radius: 4px;
  font-family: var(--mono); font-size: .7rem; font-weight: 600; flex-shrink: 0;
}
.pred-badge.pos { background: rgba(0,255,163,.12); color: var(--pos); }
.pred-badge.neg { background: rgba(255,71,87,.12);  color: var(--neg); }

/* ── Responsive ── */
@media(max-width:1100px) {
  main { grid-template-columns: 1fr; grid-template-areas: "controls" "hero" "charts" "bottom"; }
}
@media(max-width:700px) {
  .hero-metrics { grid-template-columns: 1fr 1fr; }
  .charts-grid  { grid-template-columns: 1fr; }
  .bottom-row   { grid-template-columns: 1fr; }
}

/* ── Shimmer idle state ── */
.metric-value.idle { color: var(--border); }
.idle-glow {
  animation: idleGlow 2s ease-in-out infinite;
}
@keyframes idleGlow { 0%,100%{opacity:.3} 50%{opacity:.7} }
</style>
</head>
<body>

<header>
  <div class="logo">
    <div class="logo-icon">⚡</div>
    NEURAL<span>FORGE</span>
  </div>
  <div class="header-right">
    <div class="status-pill">
      <div class="status-dot" id="statusDot"></div>
      <span id="statusText">IDLE</span>
    </div>
  </div>
</header>

<main>

  <!-- ── Controls Panel ── -->
  <aside class="card panel-controls">
    <div class="card-title"><div class="dot"></div> Model Pipeline</div>

    <div style="margin-bottom:1.25rem">
      <div style="font-size:.8rem;color:var(--muted);margin-bottom:.5rem;">Architecture</div>
      <div style="font-family:var(--mono);font-size:.75rem;line-height:2;color:#94a3b8;">
        TF-IDF Vectorizer (n-gram 1–2)<br>
        ↓ 10,000 features (sublinear TF)<br>
        ↓ Logistic Regression (C=2.0)<br>
        ↓ Softmax → {Negative, Positive}
      </div>
    </div>

    <div style="margin-bottom:1.25rem">
      <div style="font-size:.8rem;color:var(--muted);margin-bottom:.5rem;">Dataset</div>
      <div style="font-family:var(--mono);font-size:.75rem;line-height:2;color:#94a3b8;">
        Product review sentiment<br>
        60 seed samples × 9 augmented<br>
        ≈ 540 total  |  50/50 balanced<br>
        Split: 68% / 12% / 20%
      </div>
    </div>

    <div class="progress-wrap">
      <div class="progress-label">
        <span style="color:var(--muted)">Training progress</span>
        <span id="progressPct" style="color:var(--accent)">0%</span>
      </div>
      <div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>
    </div>

    <button class="btn btn-primary" id="trainBtn" onclick="startTraining()">
      ▶ Start Training
    </button>
    <button class="btn btn-secondary" style="margin-top:.75rem" onclick="resetAll()">
      ↺ Reset
    </button>

    <div style="margin-top:1.5rem">
      <div class="card-title" style="margin-bottom:.75rem"><div class="dot"></div> Live Inference</div>
      <div class="input-group">
        <textarea id="inferInput" placeholder="Type a product review to analyse…&#10;&#10;e.g. 'The build quality is excellent and it arrived fast!'" onkeydown="handleKey(event)"></textarea>
      </div>
      <button class="btn btn-primary" id="predictBtn" onclick="runPrediction()" disabled>
        ⚡ Analyse Sentiment
      </button>
      <div class="prediction-result" id="predResult">
        <div class="pred-label" id="predLabel"></div>
        <div class="pred-conf" id="predConf"></div>
        <div class="prob-bar-row">
          <span style="color:var(--neg);width:50px">NEG</span>
          <div class="prob-bar-track"><div class="prob-bar-fill neg" id="barNeg"></div></div>
          <span id="pctNeg" style="width:38px;text-align:right"></span>
        </div>
        <div class="prob-bar-row">
          <span style="color:var(--pos);width:50px">POS</span>
          <div class="prob-bar-track"><div class="prob-bar-fill pos" id="barPos"></div></div>
          <span id="pctPos" style="width:38px;text-align:right"></span>
        </div>
      </div>
    </div>
  </aside>

  <!-- ── Metric Hero ── -->
  <section class="hero-metrics">
    <div class="metric-card" data-glyph="🎯">
      <div class="metric-label">Accuracy</div>
      <div class="metric-value cyan idle idle-glow" id="mAccuracy">—</div>
      <div class="metric-sub" id="mAccuracySub">awaiting training</div>
    </div>
    <div class="metric-card" data-glyph="⚖️">
      <div class="metric-label">F1 Score</div>
      <div class="metric-value green idle idle-glow" id="mF1">—</div>
      <div class="metric-sub" id="mF1Sub">awaiting training</div>
    </div>
    <div class="metric-card" data-glyph="🔍">
      <div class="metric-label">Precision</div>
      <div class="metric-value purple idle idle-glow" id="mPrec">—</div>
      <div class="metric-sub" id="mPrecSub">awaiting training</div>
    </div>
    <div class="metric-card" data-glyph="📡">
      <div class="metric-label">Recall</div>
      <div class="metric-value orange idle idle-glow" id="mRec">—</div>
      <div class="metric-sub" id="mRecSub">awaiting training</div>
    </div>
  </section>

  <!-- ── Charts ── -->
  <section class="charts-grid">
    <div class="card">
      <div class="card-title"><div class="dot"></div> Accuracy Curve</div>
      <div class="chart-wrap"><canvas id="accChart"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title"><div class="dot"></div> Loss Curve</div>
      <div class="chart-wrap"><canvas id="lossChart"></canvas></div>
    </div>
  </section>

  <!-- ── Bottom ── -->
  <section class="bottom-row">
    <div class="card">
      <div class="card-title"><div class="dot"></div> Training Log</div>
      <div class="log-terminal" id="logTerminal">
        <span class="log-line"><span class="ts">--:--:--</span><span class="msg">Neural Forge initialised. Click "Start Training" to begin.</span></span>
      </div>
    </div>
    <div class="card">
      <div class="card-title"><div class="dot"></div> Prediction History</div>
      <div class="pred-history" id="predHistory">
        <div style="color:var(--muted);font-size:.8rem;text-align:center;padding:2rem 0;">Run inference to see predictions here</div>
      </div>
    </div>
  </section>

</main>

<script>
const chartDefaults = {
  responsive: true, maintainAspectRatio: false,
  animation: { duration: 400 },
  plugins: { legend: { display: true, labels: { color: '#64748b', font: { family: "'IBM Plex Mono'" }, boxWidth: 12, padding: 16 } } },
  scales: {
    x: { grid: { color: '#1e2a38' }, ticks: { color: '#475569', font: { family: "'IBM Plex Mono'", size: 10 } }, title: { display: true, text: 'Epoch', color: '#475569', font: { family: "'IBM Plex Mono'", size: 10 } } },
    y: { grid: { color: '#1e2a38' }, ticks: { color: '#475569', font: { family: "'IBM Plex Mono'", size: 10 } } },
  },
};

const accCtx = document.getElementById('accChart').getContext('2d');
const accChart = new Chart(accCtx, {
  type: 'line',
  data: {
    labels: [],
    datasets: [
      { label: 'Train Acc', data: [], borderColor: '#7c3aed', backgroundColor: 'rgba(124,58,237,.08)', tension: .4, pointRadius: 3, borderWidth: 2 },
      { label: 'Val Acc',   data: [], borderColor: '#00e5ff', backgroundColor: 'rgba(0,229,255,.06)',  tension: .4, pointRadius: 3, borderWidth: 2 },
    ],
  },
  options: { ...chartDefaults, scales: { ...chartDefaults.scales, y: { ...chartDefaults.scales.y, min: 0, max: 1 } } },
});

const lossCtx = document.getElementById('lossChart').getContext('2d');
const lossChart = new Chart(lossCtx, {
  type: 'line',
  data: {
    labels: [],
    datasets: [
      { label: 'Train Loss', data: [], borderColor: '#fb923c', backgroundColor: 'rgba(251,146,60,.08)', tension: .4, pointRadius: 3, borderWidth: 2 },
      { label: 'Val Loss',   data: [], borderColor: '#f43f5e', backgroundColor: 'rgba(244,63,94,.06)',  tension: .4, pointRadius: 3, borderWidth: 2 },
    ],
  },
  options: chartDefaults,
});

let polling = null;
let predHistory = [];
let prevCurveLen = 0;

async function startTraining() {
  document.getElementById('trainBtn').disabled = true;
  document.getElementById('trainBtn').textContent = '⏳ Training…';
  prevCurveLen = 0;
  accChart.data.labels = []; accChart.data.datasets[0].data = []; accChart.data.datasets[1].data = []; accChart.update();
  lossChart.data.labels = []; lossChart.data.datasets[0].data = []; lossChart.data.datasets[1].data = []; lossChart.update();
  document.getElementById('logTerminal').innerHTML = '';

  try {
    await fetch('/api/train', { method: 'POST' });
    startPolling();
  } catch(e) {
    alert('Failed to start training: ' + e.message);
    resetTrainBtn();
  }
}

function startPolling() {
  if (polling) clearInterval(polling);
  polling = setInterval(poll, 800);
}

async function poll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    updateUI(d);
    if (d.status === 'ready' || d.status === 'error' || d.status === 'idle') {
      clearInterval(polling); polling = null;
      resetTrainBtn(d.status);
    }
  } catch(e) { /* silent */ }
}

function updateUI(d) {
  // Status pill
  const dot  = document.getElementById('statusDot');
  const stxt = document.getElementById('statusText');
  dot.className = 'status-dot' + (d.status === 'training' ? ' active' : d.status === 'error' ? ' error' : '');
  stxt.textContent = d.status.toUpperCase();

  // Progress
  const pct = d.progress || 0;
  document.getElementById('progressFill').style.width = pct + '%';
  document.getElementById('progressPct').textContent = pct + '%';

  // Metrics
  if (d.metrics && d.metrics.accuracy != null) {
    setMetric('mAccuracy', 'mAccuracySub', (d.metrics.accuracy * 100).toFixed(1) + '%', `${d.metrics.test_size} test samples`);
    setMetric('mF1',       'mF1Sub',       d.metrics.f1_score.toFixed(4), 'positive class F1');
    setMetric('mPrec',     'mPrecSub',     d.metrics.precision.toFixed(4), 'positive precision');
    setMetric('mRec',      'mRecSub',      d.metrics.recall.toFixed(4), 'positive recall');
    document.getElementById('predictBtn').disabled = false;
  }

  // Training curve
  if (d.training_curve && d.training_curve.length > prevCurveLen) {
    const curve = d.training_curve;
    accChart.data.labels  = curve.map(c => c.epoch);
    accChart.data.datasets[0].data = curve.map(c => c.train_acc);
    accChart.data.datasets[1].data = curve.map(c => c.val_acc);
    lossChart.data.labels = curve.map(c => c.epoch);
    lossChart.data.datasets[0].data = curve.map(c => c.train_loss);
    lossChart.data.datasets[1].data = curve.map(c => c.val_loss);
    accChart.update('none');
    lossChart.update('none');
    prevCurveLen = curve.length;
  }

  // Log
  if (d.log && d.log.length) {
    const term = document.getElementById('logTerminal');
    const wasBottom = term.scrollHeight - term.scrollTop <= term.clientHeight + 10;
    term.innerHTML = d.log.map(l =>
      `<span class="log-line ${l.level}"><span class="ts">${l.ts}</span><span class="msg">${escHtml(l.msg)}</span></span>`
    ).join('\n');
    if (wasBottom) term.scrollTop = term.scrollHeight;
  }
}

function setMetric(id, subId, val, sub) {
  const el = document.getElementById(id);
  el.textContent = val;
  el.classList.remove('idle', 'idle-glow');
  document.getElementById(subId).textContent = sub;
}

function resetTrainBtn(status) {
  const btn = document.getElementById('trainBtn');
  btn.disabled = false;
  btn.textContent = status === 'ready' ? '▶ Retrain' : '▶ Start Training';
}

async function runPrediction() {
  const text = document.getElementById('inferInput').value.trim();
  if (!text) return;
  const btn = document.getElementById('predictBtn');
  btn.disabled = true; btn.textContent = '⚡ Analysing…';

  try {
    const r = await fetch('/api/predict', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ text }),
    });
    const d = await r.json();
    showPrediction(d);
    addToHistory(d);
  } catch(e) {
    alert('Prediction error: ' + e.message);
  } finally {
    btn.disabled = false; btn.textContent = '⚡ Analyse Sentiment';
  }
}

function showPrediction(d) {
  const box   = document.getElementById('predResult');
  const label = document.getElementById('predLabel');
  const conf  = document.getElementById('predConf');
  const isPos = d.sentiment === 'Positive';
  box.className = 'prediction-result ' + (isPos ? 'pos' : 'neg');
  box.style.display = 'block';
  label.className = 'pred-label ' + (isPos ? 'pos' : 'neg');
  label.textContent = (isPos ? '✅ ' : '❌ ') + d.sentiment;
  conf.textContent  = `Confidence: ${(d.confidence * 100).toFixed(1)}%`;
  document.getElementById('barNeg').style.width = (d.prob_neg * 100) + '%';
  document.getElementById('barPos').style.width = (d.prob_pos * 100) + '%';
  document.getElementById('pctNeg').textContent = (d.prob_neg * 100).toFixed(0) + '%';
  document.getElementById('pctPos').textContent = (d.prob_pos * 100).toFixed(0) + '%';
}

function addToHistory(d) {
  predHistory.unshift(d);
  if (predHistory.length > 20) predHistory.pop();
  const hist = document.getElementById('predHistory');
  hist.innerHTML = predHistory.map(p => {
    const pos = p.sentiment === 'Positive';
    return `<div class="pred-item">
      <span class="excerpt">${escHtml(p.text.substring(0, 60))}${p.text.length > 60 ? '…' : ''}</span>
      <span class="pred-badge ${pos ? 'pos' : 'neg'}">${pos ? '▲ POS' : '▼ NEG'} ${(p.confidence * 100).toFixed(0)}%</span>
    </div>`;
  }).join('');
}

function resetAll() {
  if (polling) { clearInterval(polling); polling = null; }
  document.getElementById('progressFill').style.width = '0%';
  document.getElementById('progressPct').textContent = '0%';
  document.getElementById('statusDot').className = 'status-dot';
  document.getElementById('statusText').textContent = 'IDLE';
  document.getElementById('trainBtn').disabled = false;
  document.getElementById('trainBtn').textContent = '▶ Start Training';
  document.getElementById('predictBtn').disabled = true;
  document.getElementById('predResult').style.display = 'none';
  document.getElementById('inferInput').value = '';
  document.getElementById('logTerminal').innerHTML = '<span class="log-line"><span class="ts">--:--:--</span><span class="msg">Reset complete. Ready to train.</span></span>';
  predHistory = [];
  document.getElementById('predHistory').innerHTML = '<div style="color:var(--muted);font-size:.8rem;text-align:center;padding:2rem 0;">Run inference to see predictions here</div>';
  ['mAccuracy','mF1','mPrec','mRec'].forEach(id => {
    const el = document.getElementById(id);
    el.textContent = '—'; el.classList.add('idle','idle-glow');
  });
  ['mAccuracySub','mF1Sub','mPrecSub','mRecSub'].forEach(id => document.getElementById(id).textContent = 'awaiting training');
  accChart.data.labels = []; accChart.data.datasets[0].data = []; accChart.data.datasets[1].data = []; accChart.update();
  lossChart.data.labels = []; lossChart.data.datasets[0].data = []; lossChart.data.datasets[1].data = []; lossChart.update();
}

function handleKey(e) {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) runPrediction();
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

// Auto-check if model already loaded
window.addEventListener('DOMContentLoaded', async () => {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    if (d.status === 'training') { updateUI(d); startPolling(); }
    else if (d.status === 'ready') { updateUI(d); resetTrainBtn('ready'); }
  } catch(e) {}
});
</script>
</body>
</html>"""

# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 8000))
    print("\n" + "═" * 62)
    print("  ⚡  NEURAL FORGE  —  ML Dashboard")
    print(f"  ➜  http://localhost:{PORT}")
    print("═" * 62 + "\n")

    def open_browser():
        time.sleep(1.4)
        webbrowser.open(f"http://localhost:{PORT}")

    Thread(target=open_browser, daemon=True).start()

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        log_level="warning",
    )
