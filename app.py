"""Blood Sugar Screening Check: should you ask for an A1C test?

DA 591 Group 4 (Fancy Kiruok, Izuchukwu Mac-Anthony and Edwin Mutwo), The Catholic University of America. Model trained on NHANES 2011-2018 (CDC) to predict abnormal A1C (5.7% or higher)
in adults without diagnosed diabetes, from survey questions only.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import base64

st.set_page_config(page_title="Blood Sugar Screening Check | DA 591 Group 4", page_icon="🩸", layout="centered")
CRIMSON, NAVY, GREY = "#A6192E", "#12284C", "#9CA3AF"

LABELS = {
    "Age": "Age", "Male": "Male sex", "BMI": "Body mass index", "HighBP_told": "Told you have high blood pressure",
    "HighChol_told": "Told you have high cholesterol", "Smoker": "Ever smoked 100+ cigarettes", "Stroke": "Past stroke",
    "HeartDisease": "Heart disease or heart attack", "Active": "Physically active", "GenHealth": "General health rating",
    "Insured": "Has health insurance", "Education": "Education level", "IncomeRatio": "Household income",
    "Race_MexicanAm": "Mexican American", "Race_OtherHisp": "Other Hispanic", "Race_Black": "Black",
    "Race_Asian": "Asian", "Race_OtherRace": "Other or multiracial", "FamHistDiab": "Parent or sibling with diabetes",
    "GestDiab": "Past gestational diabetes",
}


@st.cache_resource(show_spinner="Preparing the model (first start only, about a minute)...")
def load_model():
    path = Path(__file__).with_name("model.json")
    if not path.exists():
        import train_model
        train_model.train(str(path))
    m = json.loads(path.read_text())
    for k in ["medians", "mean", "scale", "coef"]:
        m[k] = np.array(m[k], float)
    return m


def predict(m, x):
    x = np.where(np.isnan(x), m["medians"], x)
    z = (x - m["mean"]) / m["scale"]
    contrib = z * m["coef"]
    return 1 / (1 + np.exp(-(m["intercept"] + contrib.sum()))), contrib


def cdc_score(age, male, gest, fam, hbp, active, bmi, asian):
    b1, b2, b3 = (23, 27.5, 37.5) if asian else (25, 30, 40)
    pts = (3 if age >= 60 else 2 if age >= 50 else 1 if age >= 40 else 0) + male + gest + fam + hbp + (0 if active else 1)
    pts += 3 if bmi >= b3 else 2 if bmi >= b2 else 1 if bmi >= b1 else 0
    return pts


model = load_model()

# ------------------------------------------------------------------ style
def _logo():
    p = Path(__file__).with_name("cua_logo.png")
    if p.exists():
        return f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" style="height:46px">'
    return '<span style="font-family:Georgia,serif;color:#A6192E;font-size:15px;line-height:1.1">THE CATHOLIC<br>UNIVERSITY OF AMERICA</span>'

st.markdown("""
<style>
.stApp {background:#F6F4F2;}
.block-container {padding-top:1.6rem; max-width:860px;}
header[data-testid="stHeader"] {background:transparent;}
h1,h2,h3 {letter-spacing:-0.01em;}
.card {background:#fff; border-radius:16px; box-shadow:0 1px 3px rgba(16,24,40,.06),0 1px 2px rgba(16,24,40,.04); padding:18px 22px;}
.topbar {display:flex; justify-content:space-between; align-items:center; margin-bottom:18px;}
.topbar .t1 {font-weight:700; font-size:15px; color:#1F2328; text-align:right;}
.topbar .t2 {font-size:12.5px; color:#6B7280; text-align:right;}
.hero {background:linear-gradient(135deg,#A6192E 0%,#7D1022 100%); color:#fff; border-radius:18px; padding:30px 32px;
       display:flex; gap:26px; align-items:center; box-shadow:0 10px 24px rgba(166,25,46,.22);}
.hero .eyebrow {font-size:11px; letter-spacing:.14em; font-weight:700; opacity:.85; text-transform:uppercase;}
.hero h1 {color:#fff; font-size:34px; line-height:1.12; margin:8px 0 12px; padding:0;}
.hero p {color:#fbe9ec; font-size:15px; line-height:1.55; margin:0;}
.mini {background:#fff; color:#1F2328; border-radius:12px; padding:14px 16px; min-width:215px; transform:rotate(1.5deg);
       box-shadow:0 8px 20px rgba(0,0,0,.18);}
.mini .lab {font-size:10px; letter-spacing:.12em; color:#6B7280; font-weight:700;}
.mini .row {display:flex; justify-content:space-between; font-size:13px; margin-top:10px;}
.bar {height:6px; border-radius:4px; background:#EEE; margin-top:4px; overflow:hidden;}
.bar > div {height:100%; border-radius:4px;}
.stats {display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:18px 0 8px;}
.stat .n {font-size:24px; font-weight:800; color:#A6192E;}
.stat .d {font-size:12.5px; color:#6B7280; line-height:1.35;}
.step {display:flex; align-items:center; gap:10px; margin:6px 0 2px;}
.step .num {width:28px; height:28px; border-radius:50%; background:#A6192E; color:#fff; font-weight:700; font-size:14px;
            display:flex; align-items:center; justify-content:center;}
.step .name {font-size:19px; font-weight:700; color:#1F2328;}
div[data-testid="stForm"] {background:#fff; border:none; border-radius:16px; padding:22px 26px;
                           box-shadow:0 1px 3px rgba(16,24,40,.06);}
div[data-testid="stFormSubmitButton"] button {width:100%; padding:.7rem; font-size:16px; font-weight:700; border-radius:10px;}
.banner {border-radius:16px; padding:22px 26px; color:#fff;}
.banner .eyebrow {font-size:11px; letter-spacing:.14em; font-weight:700; opacity:.85;}
.banner h2 {color:#fff; margin:6px 0 6px; font-size:26px; padding:0;}
.banner p {color:#fff; opacity:.95; margin:0; font-size:15px; line-height:1.5;}
.tiles {display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:14px;}
.tile {border-top:4px solid #A6192E;}
.tile .k {font-size:12.5px; color:#6B7280; font-weight:600;}
.tile .v {font-size:30px; font-weight:800; margin:2px 0;}
.tile .s {font-size:12.5px; color:#6B7280; line-height:1.4;}
.scale {position:relative; height:14px; border-radius:8px; margin:26px 0 6px;
        background:linear-gradient(90deg,#2E8B57 0%,#2E8B57 25%,#E0A21B 25%,#E0A21B 50%,#C0392B 50%,#C0392B 100%);}
.scale .pin {position:absolute; top:-7px; width:28px; height:28px; margin-left:-14px; border-radius:50%; background:#fff;
             border:5px solid #1F2328; box-shadow:0 2px 6px rgba(0,0,0,.25);}
.scale-lab {position:relative; height:18px; font-size:12.5px; color:#6B7280;} .scale-lab span {position:absolute; transform:translateX(-50%); white-space:nowrap;}
.st-key-drivers, div[data-testid="stVerticalBlockBorderWrapper"] {background:#fff !important; border:none !important; padding:20px 24px; border-radius:16px; box-shadow:0 1px 3px rgba(16,24,40,.06);}
.sec {font-size:19px; font-weight:700; color:#1F2328; margin:0 0 4px;}
.foot {text-align:center; font-size:12.5px; color:#6B7280; margin-top:26px; line-height:1.6;}
@media (max-width:700px){ .hero{flex-direction:column;} .stats{grid-template-columns:repeat(2,1fr);} .tiles{grid-template-columns:1fr;} .mini{transform:none;} }
</style>""", unsafe_allow_html=True)

VAL = model["validation"]; tv = VAL["tiers"]

st.markdown(f"""
<div class="card topbar">{_logo()}
  <div><div class="t1">Blood Sugar Screening Check</div><div class="t2">DA 591 Data Science and Analytic Practicum · Group 4</div></div>
</div>
<div class="hero">
  <div style="flex:1">
    <div class="eyebrow">Screening tool · CDC NHANES data with A1C blood tests</div>
    <h1>Should you ask for an A1C blood test?</h1>
    <p>Answer a few questions about your health and background. A model trained on {model['n_train']:,} US adults whose
    blood sugar was actually measured estimates your chance of <b>prediabetes or undiagnosed diabetes</b> (A1C of 5.7% or higher).</p>
  </div>
  <div class="mini">
    <div class="lab">EXAMPLE RESULT</div>
    <div class="row"><span>Chance of A1C 5.7%+</span><b>36%</b></div>
    <div class="bar"><div style="width:36%;background:#E0A21B"></div></div>
    <div class="row"><span>Risk tier</span><b style="color:#B7791F">Moderate</b></div>
    <div style="font-size:11.5px;color:#6B7280;margin-top:10px">Plus the answers that drive your estimate.</div>
  </div>
</div>
<div class="stats">
  <div class="card stat"><div class="n">{VAL['n_test']:,}</div><div class="d">adults in the test survey ({VAL['test'][-9:]})</div></div>
  <div class="card stat"><div class="n">{VAL['roc_auc']:.2f}</div><div class="d">ROC-AUC, vs 0.74 for the CDC/ADA risk test</div></div>
  <div class="card stat"><div class="n">2 min</div><div class="d">about 18 short questions</div></div>
  <div class="card stat"><div class="n">3</div><div class="d">risk tiers: low, moderate, high</div></div>
</div>
""", unsafe_allow_html=True)
st.caption("For adults 18 and older who have **not** been diagnosed with diabetes. A screening estimate, not a diagnosis.")


def step(n, name):
    st.markdown(f'<div class="step"><div class="num">{n}</div><div class="name">{name}</div></div>', unsafe_allow_html=True)

with st.form("q"):
    step(1, "About you")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 18, 100, 45)
    sex = c2.radio("Sex", ["Female", "Male"], horizontal=True)
    race = st.selectbox("Race or ethnicity", ["Non-Hispanic White", "Non-Hispanic Black", "Non-Hispanic Asian",
                                               "Mexican American", "Other Hispanic", "Other (incl. American Indian, Alaska Native, Pacific Islander) or multiracial", "Prefer not to say"],
                        help="Risk of high blood sugar differs between groups at the same weight and age. Without this, the tool "
                             "underestimates risk for some groups (for example Black and Asian adults). "
                             "Categories follow CDC NHANES; people of African or Caribbean descent are counted as Black.")
    step(2, "Body size")
    unit = st.radio("Units", ["Feet / pounds", "Centimeters / kilograms"], horizontal=True)
    c1, c2 = st.columns(2)
    if unit.startswith("Feet"):
        ft = c1.number_input("Height (feet)", 4, 7, 5); inch = c1.number_input("and inches", 0, 11, 6)
        lb = c2.number_input("Weight (pounds)", 70, 600, 170)
        bmi = 703 * lb / (12 * ft + inch) ** 2
    else:
        cm = c1.number_input("Height (cm)", 120, 220, 168); kg = c2.number_input("Weight (kg)", 30, 300, 77)
        bmi = kg / (cm / 100) ** 2
    step(3, "Health history")
    c1, c2 = st.columns(2)
    hbp = c1.checkbox("A doctor told me I have high blood pressure")
    hch = c1.checkbox("A doctor told me I have high cholesterol")
    fam = c1.checkbox("A parent, brother or sister has diabetes")
    gest = c2.checkbox("I had diabetes during a pregnancy") if sex == "Female" else False
    stroke = c2.checkbox("I have had a stroke")
    heart = c2.checkbox("I have heart disease or had a heart attack")
    smoker = c2.checkbox("I have smoked at least 100 cigarettes in my life")
    step(4, "Lifestyle and background")
    active = st.radio("Do you do moderate or vigorous exercise, or walk/bike for 10+ minutes at a time, in a typical week?",
                      ["Yes", "No"], horizontal=True) == "Yes"
    gen = st.select_slider("How would you rate your general health?", ["Excellent", "Very good", "Good", "Fair", "Poor"], value="Good")
    insured = st.radio("Do you have health insurance?", ["Yes", "No"], horizontal=True) == "Yes"
    edu = st.selectbox("Highest education", ["Less than 9th grade", "9th-11th grade", "High school or GED",
                                             "Some college or associate degree", "College graduate or above"], index=2)
    c1, c2 = st.columns(2)
    income = c1.number_input("Yearly household income (US$, optional)", 0, 1_000_000, 0, step=5000,
                             help="Leave at 0 to skip. Used as income relative to the federal poverty level.")
    hh = c2.number_input("People in your household", 1, 15, 2)
    go = st.form_submit_button("See my result  →", type="primary")

if go:
    # income-to-poverty ratio, 2026 HHS guideline (48 states and DC): $15,960 + $5,680 per extra person; NHANES caps at 5
    ratio = np.nan if income == 0 else min(income / (15960 + 5680 * (hh - 1)), 5.0)
    rmap = {"Mexican American": "MexicanAm", "Other Hispanic": "OtherHisp", "Non-Hispanic Black": "Black",
            "Non-Hispanic Asian": "Asian",
            "Other (incl. American Indian, Alaska Native, Pacific Islander) or multiracial": "OtherRace"}
    vals = {"Age": age, "Male": float(sex == "Male"), "BMI": bmi, "HighBP_told": float(hbp), "HighChol_told": float(hch),
            "Smoker": float(smoker), "Stroke": float(stroke), "HeartDisease": float(heart), "Active": float(active),
            "GenHealth": ["Excellent", "Very good", "Good", "Fair", "Poor"].index(gen) + 1, "Insured": float(insured),
            "Education": ["Less than 9th grade", "9th-11th grade", "High school or GED", "Some college or associate degree",
                          "College graduate or above"].index(edu) + 1, "IncomeRatio": ratio,
            "FamHistDiab": float(fam), "GestDiab": float(gest)}
    for v in rmap.values():
        vals[f"Race_{v}"] = np.nan if race == "Prefer not to say" else float(rmap.get(race) == v)
    x = np.array([vals[f] for f in model["features"]], float)
    p, contrib = predict(model, x)

    tier = "high" if p >= 0.5 else "moderate" if p >= 0.25 else "low"
    TIER = {"high": ("#B42318", "Higher risk", "We recommend asking your doctor for an <b>A1C blood test</b> soon."),
            "moderate": ("#B7791F", "Moderate risk", "Consider asking your doctor for an <b>A1C blood test</b> at your next visit."),
            "low": ("#2E7D4F", "Lower risk", "A blood test is less likely to find a problem now. Keep healthy habits and recheck in a few years.")}
    col, title, msg = TIER[tier]
    obs = tv[tier]["observed"]
    score = cdc_score(age, int(sex == "Male"), int(gest), int(fam), int(hbp), active, bmi, race == "Non-Hispanic Asian")
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.markdown(f"""
<div class="banner" style="background:linear-gradient(135deg,{col} 0%,{col}DD 100%)">
  <div class="eyebrow">YOUR RESULT</div><h2>{title}</h2><p>{msg}</p>
</div>
<div class="tiles">
  <div class="card tile" style="border-top-color:{col}"><div class="k">Estimated chance of A1C 5.7%+</div>
    <div class="v" style="color:{col}">{p:.0%}</div><div class="s">Average adult without diagnosed diabetes: {VAL['prevalence']:.0%}</div></div>
  <div class="card tile" style="border-top-color:#12284C"><div class="k">People in your risk group</div>
    <div class="v" style="color:#12284C">{obs:.0%}</div><div class="s">had an A1C of 5.7%+ in NHANES 2017-2018</div></div>
  <div class="card tile" style="border-top-color:#6B7280"><div class="k">CDC/ADA Prediabetes Risk Test</div>
    <div class="v" style="color:#374151">{score}<span style="font-size:16px;color:#9CA3AF"> / 10</span></div>
    <div class="s">{'High risk' if score >= 5 else 'Lower risk'} (5 or more is high risk)</div></div>
</div>
<div class="card" style="margin-top:14px">
  <div class="sec">Where your estimate falls</div>
  <div class="scale"><div class="pin" style="left:{min(max(p,0.01),0.99)*100:.1f}%"></div></div>
  <div class="scale-lab"><span style="left:12.5%">Low · under 25%</span><span style="left:37.5%">Moderate · 25-50%</span><span style="left:75%">High · 50% or more</span></div>
  <div style="font-size:12.5px;color:#6B7280;margin-top:10px">Body mass index used: {bmi:.1f}</div>
</div>
""", unsafe_allow_html=True)

    names = ["Race/ethnicity" if f.startswith("Race_") else LABELS[f] for f in model["features"]]
    df = pd.DataFrame({"factor": names, "effect": contrib}).groupby("factor", as_index=False).effect.sum()
    if race == "Prefer not to say":
        df = df[df.factor != "Race/ethnicity"]
    df = df[df.effect.abs() > 0.03].sort_values("effect", ascending=False)
    df["direction"] = np.where(df.effect > 0, "Raises your risk", "Lowers your risk")
    lim = max(0.5, float(df.effect.abs().max()) * 1.1) if len(df) else 1
    with st.container(border=True, key="drivers"):
        st.markdown('<div class="sec">What drives your estimate</div>'
                    '<div style="font-size:13px;color:#6B7280;margin-bottom:6px">How much each answer moves your estimate '
                    'compared with an average adult. Red raises it, grey lowers it.</div>', unsafe_allow_html=True)
        ch = alt.Chart(df).mark_bar(cornerRadius=4).encode(
            x=alt.X("effect:Q", title="Effect on your estimate (log-odds vs an average adult)", scale=alt.Scale(domain=[-lim, lim]),
                    axis=alt.Axis(grid=True, gridColor="#EEF0F3", domainColor="#D1D5DB", labelColor="#6B7280", titleColor="#6B7280")),
            y=alt.Y("factor:N", sort=list(df.factor), title=None, scale=alt.Scale(paddingInner=0.35),
                    axis=alt.Axis(labelLimit=280, labelFontSize=13, labelColor="#1F2328", domain=False, ticks=False, labelPadding=8)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises your risk", "Lowers your risk"], range=[CRIMSON, GREY]),
                            legend=alt.Legend(title=None, orient="bottom", labelFontSize=13)),
            tooltip=["factor", "direction"]).properties(height=alt.Step(40)).configure_view(strokeWidth=0).configure(background="#FFFFFF", font="Source Sans Pro, sans-serif")
        st.altair_chart(ch, width="stretch", theme=None)
        st.caption("Age, body mass index and blood pressure usually matter most. Things you can change, like weight and activity, lower risk over time.")

with st.expander("How this tool was built and tested"):
    st.markdown(f"""
- **Data:** CDC's National Health and Nutrition Examination Survey (NHANES), which asks survey questions **and** measures A1C with a blood test.
  Trained on {model['n_train']:,} adults 18+ without diagnosed diabetes (2011-2018).
- **Target:** A1C of 5.7% or higher (prediabetes or undiagnosed diabetes range).
- **Tested on a later survey it had not seen** ({VAL['train']} for training, {VAL['test']} for testing, {VAL['n_test']:,} adults):
  ROC-AUC **{VAL['roc_auc']:.3f}**. In our analysis this beat the CDC/ADA Prediabetes Risk Test (0.741) and the USPSTF screening rule (0.617),
  and at the same number of blood tests it found more people with high A1C.
- **Why it asks about race or ethnicity:** without it, the model underestimated risk for Black and Asian adults. With it, predictions were
  close to right for every group.
- **Limits:** a screening estimate only; only a blood test (A1C, fasting glucose or glucose tolerance test) can diagnose. A1C can read
  somewhat differently across groups. Not for pregnant people or people already diagnosed with diabetes.
""")

st.markdown('<div class="foot"><b>DA 591 Group 4:</b> Fancy Kiruok, Izuchukwu Mac-Anthony, Edwin Mutwo<br>'
            'The Catholic University of America · Model trained on CDC NHANES data · Not medical advice</div>', unsafe_allow_html=True)
