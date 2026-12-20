"""LiteIoT IDS demo app.

Start it with:   streamlit run app.py
It uses the models that are already trained (outputs/models). Nothing is trained here.
"""
# On Windows PyTorch must be imported before pandas / scikit-learn.
import torch  # noqa: F401

import html
import time

import numpy as np
import pandas as pd
import streamlit as st

from liteiot import config
from liteiot.data import clean_features, load_sample
from liteiot.labels import to_family
from liteiot.pipeline import load_trained, prepare_level

st.set_page_config(page_title="LiteIoT IDS", page_icon="🛡️", layout="centered",
                   initial_sidebar_state="collapsed")

DEMO_CSV = config.ROOT / "demo_data" / "fresh_connections.csv"

# Plain-English name, icon and one-line explanation for each attack family
FAMILY = {
    "Benign":     ("Normal traffic", "✅", "Just a smart device doing its everyday job."),
    "DDoS":       ("Flood attack (many devices)", "🌊", "Thousands of devices flood one target until it crashes."),
    "DoS":        ("Flood attack (one device)", "💥", "One device floods a target with traffic to knock it out."),
    "Mirai":      ("Botnet attack", "🤖", "Hacked smart devices, controlled by a virus called Mirai."),
    "Recon":      ("Spying / scanning", "🔦", "A hacker checking which doors and windows are open."),
    "Spoofing":   ("Impersonation", "🎭", "A device pretending to be someone it is not."),
    "Web":        ("Website hacking", "🕸️", "Sneaky inputs that try to trick a website."),
    "BruteForce": ("Password guessing", "🔑", "Trying password after password until one works."),
}
PICKS = ["Surprise me", "Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]

# ---------------------------------------------------------------- look and feel
st.markdown("""
<style>
:root { --navy:#0B1437; --navy2:#14215A; --navy3:#1C2C73; --amber:#FFB703; --amber2:#FB8500;
        --ink:#EAF0FF; --muted:#9FB0E0; --safe:#2EE6A6; --danger:#FF4D6D; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #1C2C73 0%, transparent 60%),
                     radial-gradient(900px 500px at 110% 10%, #3A1C71 0%, transparent 55%), var(--navy); }
#MainMenu, footer, header [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="collapsedControl"] { display:none !important; }
.block-container { padding-top: 2rem; max-width: 860px; }
@keyframes rise { from {opacity:0; transform: translateY(18px);} to {opacity:1; transform:none;} }
@keyframes pop  { 0% {transform: scale(.85); opacity:0;} 60% {transform: scale(1.04); opacity:1;} 100% {transform: scale(1);} }
@keyframes glow { 0%,100% {box-shadow: 0 0 0 0 rgba(255,77,109,.0);} 50% {box-shadow: 0 0 36px 4px rgba(255,77,109,.45);} }
@keyframes glowsafe { 0%,100% {box-shadow: 0 0 0 0 rgba(46,230,166,.0);} 50% {box-shadow: 0 0 36px 4px rgba(46,230,166,.35);} }
@keyframes shine { from {background-position: 0% 50%;} to {background-position: 200% 50%;} }
@keyframes grow { from {width:0;} }
.hero { text-align:center; animation: rise .7s ease-out both; margin-bottom: .5rem; }
.hero h1 { font-size: clamp(2.2rem, 6vw, 3.4rem); margin: 0; font-weight: 800; letter-spacing: -.02em;
  background: linear-gradient(90deg, #FFFFFF, var(--amber), #FFFFFF); background-size: 200% auto;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: shine 6s linear infinite; }
.hero p { color: var(--muted); font-size: clamp(1rem, 2.6vw, 1.15rem); margin-top: .4rem; }
.card { background: linear-gradient(160deg, rgba(28,44,115,.85), rgba(20,33,90,.85));
  border: 1px solid rgba(159,176,224,.18); border-radius: 22px; padding: 1.4rem 1.5rem;
  animation: rise .6s ease-out both; }
.verdict { text-align:center; padding: 2rem 1.2rem; border-radius: 26px; animation: pop .55s ease-out both; }
.verdict.attack { background: linear-gradient(160deg, rgba(255,77,109,.22), rgba(20,33,90,.9));
  border: 2px solid var(--danger); animation: pop .55s ease-out both, glow 2.2s ease-in-out .6s infinite; }
.verdict.safe { background: linear-gradient(160deg, rgba(46,230,166,.18), rgba(20,33,90,.9));
  border: 2px solid var(--safe); animation: pop .55s ease-out both, glowsafe 2.6s ease-in-out .6s infinite; }
.verdict .icon { font-size: clamp(3rem, 10vw, 4.5rem); line-height: 1; }
.verdict .big { font-size: clamp(2rem, 7vw, 3rem); font-weight: 800; margin: .3rem 0 0; }
.verdict.attack .big { color: var(--danger); } .verdict.safe .big { color: var(--safe); }
.verdict .kind { font-size: clamp(1.1rem, 3.5vw, 1.4rem); font-weight: 600; color: var(--ink); margin-top: .2rem; }
.verdict .why { color: var(--muted); margin-top: .3rem; }
.chips { display:flex; flex-wrap:wrap; gap:.6rem; justify-content:center; margin-top: 1.1rem; }
.chip { background: rgba(11,20,55,.6); border: 1px solid rgba(159,176,224,.25); border-radius: 999px;
  padding: .45rem .9rem; font-size: .95rem; color: var(--ink); animation: rise .6s ease-out both; }
.chip b { color: var(--amber); }
.stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: 1rem 0; }
.stat { text-align:center; } .stat .num { font-size: clamp(2rem, 6vw, 2.8rem); font-weight: 800; color: var(--amber); }
.stat .lbl { color: var(--muted); font-size: .95rem; }
.bar-row { margin: .9rem 0; } .bar-row .lbl { display:flex; justify-content:space-between; font-size: .95rem; }
.bar { height: 14px; border-radius: 999px; background: rgba(11,20,55,.7); overflow:hidden; margin-top:.3rem; }
.bar > span { display:block; height:100%; border-radius: 999px; animation: grow 1.2s ease-out both; }
.bar .s { background: linear-gradient(90deg, var(--amber2), var(--amber)); }
.bar .t { background: linear-gradient(90deg, #4C6FFF, #8AA2FF); }
.steps { display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; }
.step { text-align:center; } .step .n { font-size: 2.2rem; } .step h4 { margin: .4rem 0 .2rem; color: var(--amber); }
.step p { color: var(--muted); font-size: .95rem; margin: 0; }
.muted { color: var(--muted); }
div.stButton > button { width:100%; border-radius: 16px; padding: .9rem 1rem; font-size: 1.15rem; font-weight: 700;
  background: linear-gradient(90deg, var(--amber2), var(--amber)); color: #1A1300; border: none;
  transition: transform .15s ease, box-shadow .15s ease; }
div.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 10px 28px rgba(255,183,3,.35); color:#1A1300; }
div.stButton > button:active { transform: translateY(0); }
[data-baseweb="tab-list"] { gap: .4rem; justify-content: center; flex-wrap: wrap; }
[data-baseweb="tab"] { font-size: 1.05rem; padding: .6rem 1rem; border-radius: 12px 12px 0 0; }
[data-testid="stPills"] { justify-content:center; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Waking up the detector...")
def models():
    out = {}
    for lv in config.LEVELS:
        student, teacher, pre, enc = load_trained(lv)
        dummy = np.zeros((1, len(pre.features)), np.float32)
        student.predict_proba(dummy)   # warm up so the timing shown is fair
        teacher.predict_proba(dummy)
        out[lv] = dict(student=student, teacher=teacher, pre=pre, names=[str(c) for c in enc.classes_])
    return out


@st.cache_data(show_spinner="Loading test connections...")
def unseen_rows():
    """Connections that no model saw during training."""
    df = load_sample()
    idx = None
    for lv in config.LEVELS:
        s = set(prepare_level(lv).X_test.index)
        idx = s if idx is None else idx & s
    out = df.loc[sorted(idx)].reset_index(drop=True)
    out["family"] = out["label"].map(to_family)
    return out


def check(raw: pd.DataFrame, level: int, who="student"):
    m = models()[level]
    X = m["pre"].transform(clean_features(raw[m["pre"].features]))
    t0 = time.perf_counter()
    probs = m[who].predict_proba(X)
    ms = (time.perf_counter() - t0) * 1000
    return probs, ms, m["names"]


def results(level):
    p = config.RESULT_DIR / f"teacher_student_level{level}.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p).set_index("model")
    return t.loc["LiteIoT student (int8, router)"], t.loc["Teacher (LightGBM)"]


# ---------------------------------------------------------------- header
st.markdown("""
<div class="hero">
  <h1>🛡️ LiteIoT IDS</h1>
  <p>A tiny security guard for your smart home.<br>Small enough to live inside your Wi-Fi router.</p>
</div>
""", unsafe_allow_html=True)

tab_try, tab_results, tab_how = st.tabs(["🔍  Try it", "🏆  Results", "💡  How it works"])

# ---------------------------------------------------------------- tab 1: try it
with tab_try:
    st.markdown("<p class='muted' style='text-align:center'>Pick a kind of traffic, then press the button. "
                "The guard has <b>never seen</b> these connections before.</p>", unsafe_allow_html=True)
    pick = st.pills("Kind of traffic", PICKS, default="Surprise me", label_visibility="collapsed",
                    format_func=lambda k: k if k == "Surprise me" else f"{FAMILY[k][1]} {FAMILY[k][0]}")
    pick = pick or "Surprise me"
    go = st.button("🚦  Check a connection", type="primary")

    pool = unseen_rows()
    if go or "row" not in st.session_state or st.session_state.get("last_pick") != pick:
        st.session_state.last_pick = pick
        sub = pool if pick == "Surprise me" else pool[pool["family"] == pick]
        st.session_state.row = sub.sample(1).iloc[[0]] if len(sub) else pool.sample(1).iloc[[0]]
    row = st.session_state.row
    true_fam = row["family"].iloc[0]

    probs, ms, names = check(row, 8)
    k = int(np.argmax(probs[0]))
    fam = names[k]
    label, icon, why = FAMILY[fam]
    attack = fam != "Benign"
    sure = probs[0][k]
    right = fam == true_fam

    st.markdown(f"""
<div class="verdict {'attack' if attack else 'safe'}" key="{time.time()}">
  <div class="icon">{'🚨' if attack else '✅'}</div>
  <div class="big">{'ATTACK!' if attack else 'SAFE'}</div>
  <div class="kind">{icon} {html.escape(label)}</div>
  <div class="why">{html.escape(why)}</div>
  <div class="chips">
    <span class="chip">The guard is <b>{sure:.0%}</b> sure</span>
    <span class="chip">Decided in <b>{ms:.2f} ms</b></span>
    <span class="chip">Real answer: <b>{FAMILY[true_fam][1]} {html.escape(FAMILY[true_fam][0])}</b> {'✔️' if right else '❌'}</span>
  </div>
</div>
""", unsafe_allow_html=True)

    tprobs, tms, _ = check(row, 8, "teacher")
    t_fam = names[int(np.argmax(tprobs[0]))]
    r34 = check(row, 34)
    exact = r34[2][int(np.argmax(r34[0][0]))]
    st.markdown(f"""
<div class="card" style="margin-top:1rem">
  <b>🧒 Tiny guard (3 KB, on the router):</b> {FAMILY[fam][1]} {html.escape(FAMILY[fam][0])}<br>
  <b>🎓 Big teacher model (MBs, too big for a router):</b> {FAMILY[t_fam][1]} {html.escape(FAMILY[t_fam][0])}
  {'<span class="muted"> · they agree</span>' if t_fam == fam else '<span class="muted"> · they disagree</span>'}<br>
  <span class="muted">Exact attack name the tiny guard guessed: <code>{html.escape(exact)}</code>
  (real: <code>{html.escape(row['label'].iloc[0])}</code>)</span>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 2: results
with tab_results:
    r2, r8, r34 = results(2), results(8), results(34)
    if r8 is not None:
        s8, t8 = r8
        st.markdown(f"""
<div class="card">
  <div class="stats">
    <div class="stat"><div class="num">{s8.size_kb:.1f} KB</div><div class="lbl">size of our tiny guard</div></div>
    <div class="stat"><div class="num">{t8.size_kb / s8.size_kb:,.0f}×</div><div class="lbl">smaller than the big model</div></div>
    <div class="stat"><div class="num">{s8.latency_ms:.2f} ms</div><div class="lbl">to check one connection</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

        def bar(name, s, t):
            return f"""
<div class="bar-row"><div class="lbl"><span>{name}</span><span><b style="color:var(--amber)">{s:.0%}</b> vs {t:.0%}</span></div>
  <div class="bar"><span class="s" style="width:{s * 100:.1f}%"></span></div>
  <div class="bar"><span class="t" style="width:{t * 100:.1f}%"></span></div></div>"""
        rows = "".join(bar(n, r[0].accuracy, r[1].accuracy) for n, r in
                       (("Attack or normal?", r2), ("Which kind of attack? (8 kinds)", r8),
                        ("Exact attack name? (34 names)", r34)) if r is not None)
        st.markdown(f"""
<div class="card" style="margin-top:1rem">
  <h3 style="margin-top:0">How many does it get right?</h3>
  <p class="muted">Out of 35,419 connections it never saw.
  <span style="color:var(--amber)">■</span> tiny guard &nbsp; <span style="color:#8AA2FF">■</span> big model</p>
  {rows}
  <p class="muted" style="margin-bottom:0">The tiny guard is almost as good, while being thousands of times smaller.</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h3 style='text-align:center;margin-top:1.6rem'>Test it on brand-new traffic</h3>"
                "<p class='muted' style='text-align:center'>4,486 connections from a file we never used for training.</p>",
                unsafe_allow_html=True)
    if st.button("⚡  Scan 4,486 new connections"):
        if not DEMO_CSV.exists():
            st.warning("demo_data/fresh_connections.csv is missing.")
        else:
            df = pd.read_csv(DEMO_CSV)
            df.columns = [c.strip() for c in df.columns]
            probs, ms, names = check(df, 2)
            pred = np.array(names)[probs.argmax(1)]
            truth = np.where(df["Label"].map(lambda v: to_family(v) == "Benign"), "Benign", "Attack")
            n_att = int((pred == "Attack").sum())
            acc = float((pred == truth).mean())
            st.markdown(f"""
<div class="card" style="margin-top:.6rem">
  <div class="stats">
    <div class="stat"><div class="num">{len(df):,}</div><div class="lbl">connections checked</div></div>
    <div class="stat"><div class="num">{n_att:,}</div><div class="lbl">attacks found 🚨</div></div>
    <div class="stat"><div class="num">{acc:.0%}</div><div class="lbl">answers correct</div></div>
    <div class="stat"><div class="num">{ms:.0f} ms</div><div class="lbl">for all of them</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 3: how it works
with tab_how:
    st.markdown("""
<div class="card">
  <h3 style="margin-top:0">The problem</h3>
  <p>Smart cameras, plugs and bulbs are easy to hack. Hackers use them to flood websites and spy on homes.
  Good attack detectors exist, but they are too big for a home router.</p>
  <h3>Our idea: a teacher and a student</h3>
  <p>Like a senior doctor training an intern. A <b>big model</b> learns first. Then a <b>tiny model</b> learns
  by copying it. Only the tiny one goes on the router.</p>
</div>
<div class="steps" style="margin-top:1rem">
  <div class="card step"><div class="n">📚</div><h4>1. Learn</h4><p>Study 236,000 real examples of normal traffic and 33 kinds of attack.</p></div>
  <div class="card step"><div class="n">🎓</div><h4>2. Teacher</h4><p>A big model learns to spot attacks. Very good, but megabytes big.</p></div>
  <div class="card step"><div class="n">🧒</div><h4>3. Student</h4><p>A tiny model copies the teacher, paying extra attention to rare attacks.</p></div>
  <div class="card step"><div class="n">📶</div><h4>4. Router</h4><p>The tiny model is shrunk to about 3 KB and can run on a home router.</p></div>
</div>
<p class="muted" style="text-align:center;margin-top:1.2rem">Data: CICIoT2023, Canadian Institute for Cybersecurity ·
Information Security project by Sehar Tariq (231196) and Radeel Ayesha (231176)</p>
""", unsafe_allow_html=True)
