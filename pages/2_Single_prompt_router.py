"""EcoRoute demo app. Run: streamlit run app.py"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ecoroute.catalog import TASK_LABELS, LENGTH_TOKENS
from ecoroute.recommend import Request, recommend, savings, concise_factor, pareto, OBJECTIVES
from ecoroute.classify import classify, length_hint
from ecoroute.evaluate import WORKLOADS

st.set_page_config(page_title="EcoRoute · single prompt", page_icon="🌱", layout="wide")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


@st.cache_data
def load_catalog() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "catalog.csv", parse_dates=["measured_on"])


cat = load_catalog()
models = sorted(cat["Model"].unique())
UNITS = {"carbon": ("carbon_g", "gCO₂e"), "water": ("water_ml", "mL"), "energy": ("energy_wh", "Wh")}

st.title("🌱 Single-prompt router")
st.caption("Pick the lowest-footprint LLM setup that still meets the quality your task needs. "
           f"Data: {cat['Model'].nunique()} models, measurements up to {cat['measured_on'].max():%d %b %Y}. Runs offline, no API key.")

with st.sidebar:
    st.header("Your request")
    prompt = st.text_area("Paste a prompt (optional, used to detect the task)", height=90,
                          placeholder="e.g. Fix the bug in this Python function...")
    auto_task, hits = classify(prompt) if prompt.strip() else ("general", [])
    tasks = list(TASK_LABELS)
    task = st.selectbox("Task", tasks, index=tasks.index(auto_task), format_func=TASK_LABELS.get,
                        help="Detected from the prompt when you paste one" + (f" (matched: {', '.join(hits)})" if hits else ""))
    lengths = list(LENGTH_TOKENS)
    length = st.selectbox("Expected answer length", lengths, index=lengths.index(length_hint(prompt) if prompt.strip() else "Medium"),
                          format_func=lambda l: f"{l} (~{LENGTH_TOKENS[l]} tokens)")
    baseline = st.selectbox("Your current model (baseline)", models, index=models.index("GPT-5 (high)"))
    floor = st.slider("Keep at least this share of the baseline's quality", 0.70, 1.00, 0.95, 0.01,
                      help="Quality = the benchmarks that match the task (e.g. LiveCodeBench, SciCode, Terminal-Bench for coding)")
    objective = st.radio("Minimise", list(OBJECTIVES), horizontal=True)
    with st.expander("More constraints"):
        max_lat = st.number_input("Max response time (s), 0 = no limit", 0.0, 600.0, 0.0, 5.0)
        hosts = st.multiselect("Allowed hosts (empty = any)", sorted(cat["Host"].unique()))
        no_shift = st.checkbox("No burden shifting (never worse on carbon, water or energy)", True)
        excl = st.checkbox("Exclude models with known data caveats", False)
        concise = st.slider("Concise mode: cut answer length by", 0, 60, 0, 5, format="%d%%") / 100
        volume = st.number_input("Queries per month", 1_000, 1_000_000_000, 100_000, 10_000)

req = Request(task=task, length=length, objective=objective, baseline_model=baseline, quality_floor=floor,
              max_latency_s=max_lat or None, allowed_hosts=hosts, no_burden_shift=no_shift, exclude_caveats=excl)
try:
    r = recommend(cat, req)
except ValueError as e:
    st.warning(f"{e}. Pick another baseline or task.")
    st.stop()

b, p, q = r["baseline"], r["pick"], f"q_{task}"
k = concise_factor(concise)
s = savings(b, p, task)
tab1, tab2, tab3 = st.tabs(["Recommendation", "Workload simulator", "Method & data"])

with tab1:
    if r["feasible"] == 0:
        st.info("No model meets every constraint, so EcoRoute keeps your baseline. Loosen the quality floor or latency limit.")
    st.subheader(f"Use **{p['Model']}** ({p['Host']}) for {TASK_LABELS[task].lower()}")
    c1, c2, c3, c4, c5 = st.columns(5)
    pct = lambda x: f"{x:+.0f}%"
    c1.metric("Carbon / query", f"{p['carbon_g'] * k:.2f} g", pct(100 * (p['carbon_g'] * k / b['carbon_g'] - 1)), delta_color="inverse")
    c2.metric("Water / query", f"{p['water_ml'] * k:.1f} mL", pct(100 * (p['water_ml'] * k / b['water_ml'] - 1)), delta_color="inverse")
    c3.metric("Energy / query", f"{p['energy_wh'] * k:.2f} Wh", pct(100 * (p['energy_wh'] * k / b['energy_wh'] - 1)), delta_color="inverse")
    c4.metric("Quality kept", f"{s['quality_retained_pct']:.0f}%", help=f"Task score {p[q]:.2f} vs baseline {b[q]:.2f}")
    c5.metric("Response time", f"{p['latency_s'] * k:.0f} s", pct(s["latency_change_pct"]), delta_color="inverse")
    saved_kg = (b["carbon_g"] - p["carbon_g"] * k) * volume / 1000
    saved_m3 = (b["water_ml"] - p["water_ml"] * k) * volume / 1e6
    st.success(f"At {volume:,} queries a month this saves about **{saved_kg:,.0f} kg CO₂e** and **{saved_m3:,.1f} m³ of water** "
               f"versus {baseline}. Range across the dataset's min/max scenarios: "
               f"{100 * (1 - p['carbon_g_hi'] * k / b['carbon_g_lo']):.0f}% to {100 * (1 - p['carbon_g_lo'] * k / b['carbon_g_hi']):.0f}% less carbon.")
    notes = []
    if p["caveat_streamed_thinking"]:
        notes.append(f"Footprint scaled up ×{p['thinking_adj_factor']:.1f} because this model streams its thinking and the raw data under-counts it.")
    if p["caveat_size_label"]:
        notes.append("The dataset's size label for this model looks wrong, so its power assumption (and footprint) is uncertain.")
    for n in notes:
        st.caption("⚠️ " + n)

    obj_col, unit = UNITS[objective]
    cand = r["candidates"].dropna(subset=[q])
    front = pareto(cand, task, objective)
    fig = go.Figure()
    ok = cand[cand["Model"].isin(r["alternatives"]["Model"]) | (cand[q] >= r["floor"])]
    fig.add_trace(go.Scatter(x=cand[obj_col], y=cand[q], mode="markers", name="Other models",
                             marker=dict(color=GREY, size=8, line=dict(color="white", width=1.5)), text=cand["Model"],
                             hovertemplate="%{text}<br>%{x:.2f} " + unit + "<br>score %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=front[obj_col], y=front[q], mode="lines", name="Efficiency frontier",
                             line=dict(color="#191919", width=1.2, dash="dash", shape="hv"), hoverinfo="skip"))
    fig.add_hline(y=r["floor"], line=dict(color=ORANGE, width=1, dash="dot"), annotation_text="quality floor", annotation_position="bottom right")
    for row, col, name in [(b, ORANGE, "Baseline"), (p, BLUE, "EcoRoute pick")]:
        fig.add_trace(go.Scatter(x=[row[obj_col]], y=[row[q]], mode="markers+text", name=name, text=[row["Model"]], textposition="top center",
                                 marker=dict(color=col, size=14, line=dict(color="white", width=2))))
    fig.update_layout(height=430, xaxis_type="log", xaxis_title=f"{objective.title()} per query ({unit}, log scale)",
                      yaxis_title=f"{TASK_LABELS[task]} score", plot_bgcolor="white", legend=dict(orientation="h", y=-0.2),
                      margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(gridcolor="#e6e6e6"); fig.update_yaxes(gridcolor="#e6e6e6")
    st.plotly_chart(fig, width='stretch')

    st.markdown("**Other options that meet your constraints**")
    alt = r["alternatives"][["Model", "Host", q, "carbon_g", "water_ml", "energy_wh", "latency_s"]].rename(columns={
        q: "Task score", "carbon_g": "gCO₂e", "water_ml": "mL water", "energy_wh": "Wh", "latency_s": "Response s"})
    st.dataframe(alt.round(2), hide_index=True, width='stretch')

with tab2:
    st.markdown("Estimate savings for a whole team. Each task in the mix is routed separately.")
    preset = st.selectbox("Start from a profile", list(WORKLOADS))
    mix = {}
    cols = st.columns(4)
    for i, t in enumerate([t for t in TASK_LABELS if t != "general"]):
        mix[t] = cols[i % 4].number_input(TASK_LABELS[t], 0, 100, int(100 * WORKLOADS[preset].get(t, 0)), 5, key=f"mix_{t}")
    tot = sum(mix.values()) or 1
    rows = []
    for t, w in mix.items():
        if not w:
            continue
        rr = recommend(cat, Request(task=t, length=length, objective=objective, baseline_model=baseline, quality_floor=floor,
                                    max_latency_s=max_lat or None, allowed_hosts=hosts, no_burden_shift=no_shift, exclude_caveats=excl))
        rows.append(dict(Task=TASK_LABELS[t], Share=w / tot, Model=rr["pick"]["Model"],
                         base_c=rr["baseline"]["carbon_g"], eco_c=rr["pick"]["carbon_g"] * k,
                         base_w=rr["baseline"]["water_ml"], eco_w=rr["pick"]["water_ml"] * k,
                         Quality=100 * rr["pick"][f"q_{t}"] / rr["baseline"][f"q_{t}"]))
    W = pd.DataFrame(rows)
    if len(W):
        bc, ec = (W.Share * W.base_c).sum(), (W.Share * W.eco_c).sum()
        bw, ew = (W.Share * W.base_w).sum(), (W.Share * W.eco_w).sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Carbon per month", f"{ec * volume / 1e3:,.0f} kg", f"{100 * (ec / bc - 1):+.0f}% vs baseline", delta_color="inverse")
        m2.metric("Water per month", f"{ew * volume / 1e6:,.1f} m³", f"{100 * (ew / bw - 1):+.0f}% vs baseline", delta_color="inverse")
        m3.metric("Lowest quality kept", f"{W.Quality.min():.0f}%")
        st.dataframe(W[["Task", "Share", "Model", "Quality"]].assign(Share=lambda d: (100 * d.Share).round(0), Quality=lambda d: d.Quality.round(0)),
                     hide_index=True, width='stretch')

with tab3:
    st.markdown("""
**How the footprint is estimated (from the challenge dataset).** Energy = request duration × power draw × PUE.
Carbon = energy × grid carbon intensity. Water = energy × (site WUE / PUE + source WUE). Duration comes from measured
time-to-first-token and tokens per second.

**What EcoRoute does.** For the chosen task it keeps the models whose task benchmarks reach the quality floor
(relative to your current model), applies your latency/host limits, refuses picks that are worse on any impact
(no burden shifting), then picks the lowest footprint.

**Data clean-up applied.** Frozen day-to-day copies removed (37% of rows after May 2026), duplicates averaged,
"--" placeholders, Unicode minus signs and thousands separators parsed, a duplicated model name merged, and
streamed-thinking models scaled up to count their hidden thinking time. See DATA.md and the analysis report.

**Limits.** Footprints are modelled, not metered. Benchmarks are a proxy for quality on your own prompts.
""")
    st.dataframe(cat[cat["length"] == length][["Model", "Company", "Host", "Size", "carbon_g", "water_ml", "energy_wh", "latency_s", "measured_on"]]
                 .sort_values("carbon_g").round(3), hide_index=True, width='stretch')
