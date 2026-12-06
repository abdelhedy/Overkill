"""EcoRoute project advisor. Run: streamlit run app.py   (opens in your browser, runs fully offline)

Point it at a project folder (and optionally paste the prompt you are about to send). It works out which
capabilities the project really needs, then recommends the lowest-footprint model that keeps your current
model's quality on THOSE capabilities, and shows how much CO2 and water that saves.
"""
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ecoroute.catalog import TASK_LABELS, LENGTH_TOKENS
from ecoroute.profiler import profile_folder, combine, required, CAPS
from ecoroute.prompt_model import prompt_profile
from ecoroute.attachments import attachment_profile, merge, _text
from ecoroute import slm
from ecoroute.recommend import recommend_profile, recommend_general, concise_factor, OBJECTIVES

st.set_page_config(page_title="EcoRoute", page_icon="🌱", layout="wide")
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
ROOT = Path(__file__).resolve().parent


@st.cache_data
def load_catalog() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "catalog.csv", parse_dates=["measured_on"])


@st.cache_data(show_spinner="Scanning project…")
def cached_profile(folder: str):
    return profile_folder(folder)


def browse_folder() -> str | None:
    """Native folder picker (desktop only). Silently unavailable on headless machines."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw(); root.wm_attributes("-topmost", 1)
        path = filedialog.askdirectory(); root.destroy()
        return path or None
    except Exception:
        return None


@st.cache_data(show_spinner="Asking the local SLM…")
def cached_judge(prompt: str, summary: str, attachments: str, model: str):
    return slm.judge(prompt, summary, attachments, model=model)


cat = load_catalog()
LEVELS = {1: "(minor)", 2: "(important)", 3: "(core)"}
models = sorted(cat["Model"].unique())
label = lambda c: TASK_LABELS.get(c, c)

st.title("🌱 EcoRoute: right-size your LLM for your project")
st.caption("Most people use one flagship model for everything. EcoRoute reads your project, finds the capabilities it actually "
           "needs (coding, maths, visual…) and picks the lowest-footprint model that keeps your quality on those. "
           f"Data: {cat['Model'].nunique()} models from the MindShift dataset, measured up to {cat['measured_on'].max():%d %b %Y}. "
           "Runs offline; your files never leave your machine.")

with st.sidebar:
    st.header("1 · Your project")
    if "folder" not in st.session_state:
        st.session_state.folder = ""
    if st.button("📁 Browse…", help="Opens your system's folder picker"):
        picked = browse_folder()
        if picked:
            st.session_state.folder = picked
        else:
            st.info("Folder picker unavailable here. Paste the path instead.")
    folder = st.text_input("Project folder", key="folder", placeholder="/home/me/my-project")
    prompt = st.text_area("2 · Your prompt (optional)", height=100, placeholder="e.g. Add a /users endpoint and write tests")
    uploads = st.file_uploader("Attach documents to the prompt (optional)", accept_multiple_files=True,
                               help="Files you would send with the prompt: images, PDFs, Word, slides, code, data. "
                                    "Read locally; an image or scanned PDF requires visual skills, a long document requires long context.")
    st.header("3 · Your settings")
    baseline = st.selectbox("Model you use today (baseline)", models, index=models.index("GPT-5 (high)"))
    use_slm = st.checkbox("Use the local SLM (Ollama) to judge skills and task complexity", value=True,
                          help="Small model running on your machine via Ollama. Falls back to the rules if it is not running.")
    auto_floor = st.checkbox("Set the quality floor from task complexity", value=True, disabled=not use_slm,
                             help="Easy (1-2): 85% · Standard (3): 95% · Hard (4-5): 100% of your model's score on every needed skill")
    floor = st.slider("Keep at least this share of its quality on needed skills", 0.80, 1.00, 0.95, 0.01,
                      help="Used when the floor is not set from complexity")
    lengths = list(LENGTH_TOKENS)
    length = st.selectbox("Typical answer length", lengths, index=1, format_func=lambda l: f"{l} (~{LENGTH_TOKENS[l]} tokens)")
    objective = st.radio("Minimise", list(OBJECTIVES), horizontal=True)
    with st.expander("More"):
        w_prompt = st.slider("Weight of the prompt vs the project", 0.0, 1.0, 0.4, 0.05)
        slm_model = st.text_input("Ollama model", slm.DEFAULT_MODEL)
        threshold = st.slider("A capability is 'needed' above this weight", 0.05, 0.30, 0.12, 0.01)
        hosts = st.multiselect("Allowed hosts (empty = any)", sorted(cat["Host"].unique()))
        volume = st.number_input("Queries per month", 100, 100_000_000, 10_000, 1_000)

# ---------- profile ----------
proj, ev, scan = (None, {}, None)
if folder.strip():
    if not Path(folder).expanduser().is_dir():
        st.error(f"Folder not found: {folder}")
        st.stop()
    proj, ev, scan = cached_profile(str(Path(folder).expanduser()))
pr, method = prompt_profile(prompt)
att, att_ev = attachment_profile([(f.name, f.getvalue()) for f in uploads]) if uploads else ({}, {})
# ---------- SLM: skills + complexity ----------
judged = None
if use_slm:
    att_text = " ".join(_text(f.name, f.getvalue())[0][:1500] for f in uploads) if uploads else ""
    att_names = ", ".join(f.name for f in uploads) if uploads else ""
    summary = slm.project_summary(scan, str(Path(folder).expanduser()) if proj else None)
    if prompt.strip() or summary or att_names:
        judged = cached_judge(prompt, summary, (f"Files: {att_names}. " + att_text) if att_names else "", slm_model)
        if judged is None:
            st.sidebar.warning(f"SLM not reachable at {slm.OLLAMA_URL} (model {slm_model}). Using the rules only. "
                               f"Start it with: ollama pull {slm_model}")
slm_prof = slm.to_profile(judged["levels"]) if judged else {}
pr = merge(pr, att, slm_prof)
if judged:
    length = judged["answer_length"]
    if auto_floor:
        floor = slm.FLOOR_BY_COMPLEXITY[judged["complexity"]]
if not proj and not prompt.strip() and not att:
    st.info("👈 Choose a project folder, paste a prompt and/or attach documents to get a recommendation.")
    st.stop()
needs = combine(proj, pr, w_prompt)
need = required(needs, threshold)

try:
    r = recommend_profile(cat, need, needs, baseline, floor, length, objective, allowed_hosts=hosts)
except ValueError as e:
    st.warning(f"{e}. Pick another baseline.")
    st.stop()
b, p = r["baseline"], r["pick"]
blind = recommend_general(cat, baseline, floor, length)

# ---------- headline ----------
st.subheader("Recommendation")
if judged:
    cx = judged["complexity"]
    st.info(f"**Task complexity {cx}/5** ({['', 'trivial', 'easy', 'standard', 'hard', 'expert'][cx]}): {judged['reason']}  \n"
            f"Quality floor **{floor:.0%}**{' (from complexity)' if auto_floor else ''} · answer length **{length}** · "
            f"skills seen by the SLM: {', '.join(f'{label(k)} {LEVELS[v]}' for k, v in judged['levels'].items()) or 'none'} · "
            f"{judged['model']} on your machine, {judged['seconds']} s")
if p["Model"] == b["Model"]:
    st.success(f"**Keep {b['Model']}.** No lower-footprint model keeps {floor:.0%} of its quality on "
               f"{', '.join(map(label, need))}{' with these constraints' if hosts else ''}.")
else:
    st.success(f"**Switch from {b['Model']} to {p['Model']}** for this project. It keeps "
               f"{r['quality_kept']:.0f}% of the baseline's quality on what you need "
               f"({', '.join(map(label, need))}) and is {r['overprovision_x']['carbon']:.1f}× lighter on carbon.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("CO₂ saved per query", f"{r['saved']['carbon']:.0f}%", f"{(b['carbon_g'] - p['carbon_g']) * volume / 1000:,.1f} kg/month", delta_color="off")
c2.metric("Water saved per query", f"{r['saved']['water']:.0f}%", f"{(b['water_ml'] - p['water_ml']) * volume / 1000:,.0f} L/month", delta_color="off")
c3.metric("Quality kept on needed skills", f"{r['quality_kept']:.0f}%")
c4.metric("Over-provisioning of baseline", f"{r['overprovision_x']['carbon']:.1f}×",
          help="Baseline footprint ÷ footprint of the model this project actually needs")

left, right = st.columns([1, 1])
with left:
    st.markdown("**What your project needs**")
    shown = sorted([(k, v) for k, v in needs.items() if v > 0.01], key=lambda x: -x[1])
    fig = go.Figure(go.Bar(x=[v * 100 for _, v in shown][::-1], y=[label(k) for k, _ in shown][::-1], orientation="h",
                           marker_color=[BLUE if k in need else GREY for k, _ in shown][::-1],
                           hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    fig.update_layout(height=40 + 34 * len(shown), margin=dict(l=0, r=10, t=10, b=10), xaxis_title=None,
                      plot_bgcolor="white", xaxis=dict(gridcolor="#eee"))
    st.plotly_chart(fig, width='stretch')
    st.caption("Blue = needed (must keep quality). Grey = minor signal, not required."
               + (f" Prompt read by: {method}." if method != "none" else ""))
    if ev or att_ev:
        with st.expander("Why? Evidence from your files and attachments"):
            for k in need:
                for e in ev.get(k, [])[:5]:
                    st.markdown(f"- **{label(k)}** (project): {e}")
                for e in att_ev.get(k, [])[:5]:
                    st.markdown(f"- **{label(k)}** (attachment): {e}")
    if scan:
        st.caption(f"Scanned {scan.get('n_files', sum(scan['ext_count'].values()))} files.")
with right:
    st.markdown("**Benchmark score on needed skills (0–100): baseline vs pick**")
    rows = [{"Capability": label(k), b["Model"]: 100 * b[f"q_{k}"], p["Model"] + " ": 100 * p[f"q_{k}"]} for k in need]
    st.dataframe(pd.DataFrame(rows).set_index("Capability").round(1), width='stretch')
    if r["unneeded_strengths"]:
        st.markdown("**You are paying for strengths you don't use**")
        st.caption(", ".join(f"{label(t)} ({100 * s:.0f}/100)" for t, s in r["unneeded_strengths"]) +
                   f": {b['Model']} is strong here, but this project does not need it.")
    st.markdown("**Capability-blind alternative** (cheapest model with ≥ floor of the *overall* score)")
    bq = min(blind[f"q_{k}"] / b[f"q_{k}"] for k in need) * 100
    st.caption(f"{blind['Model']}: {100 * (1 - blind['carbon_g'] / b['carbon_g']):.0f}% less CO₂, but worst needed skill "
               f"at {bq:.1f}% of baseline " + ("✅" if bq >= floor * 100 - 1e-6 else "❌ below your floor"))

st.subheader("Other good options")
alt = r["alternatives"].copy()
cols = ["Model", "Host", "carbon_g", "water_ml", "energy_wh", "latency_s", "quality_kept"]
st.dataframe(alt[cols].rename(columns={"carbon_g": "gCO₂e/query", "water_ml": "mL water/query", "energy_wh": "Wh/query",
                                       "latency_s": "latency (s)", "quality_kept": "quality kept %"}).round(2),
             hide_index=True, width='stretch')
st.caption(f"{r['feasible']} models meet your floor. Footprints are per query at '{length}' length, from the challenge dataset's "
           "energy, carbon and water columns (median of the last 14 days of measurements). Quality = Artificial Analysis "
           "benchmark columns of the same dataset. See README for method and limits.")
