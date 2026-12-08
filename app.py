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

st.set_page_config(page_title="Blood Sugar Screening Check", page_icon="🩸", layout="centered")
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

st.title("Blood Sugar Screening Check")
st.write("Answer a few questions to estimate your chance of having **prediabetes or undiagnosed diabetes** "
         "(an A1C of 5.7% or higher), and whether it is worth asking your doctor for a blood test.")
st.caption("For adults 18 and older who have **not** been diagnosed with diabetes. This is a screening estimate, not a diagnosis.")

with st.form("q"):
    st.subheader("About you")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 18, 100, 45)
    sex = c2.radio("Sex", ["Female", "Male"], horizontal=True)
    race = st.selectbox("Race or ethnicity", ["Non-Hispanic White", "Non-Hispanic Black", "Non-Hispanic Asian",
                                               "Mexican American", "Other Hispanic", "Other (incl. American Indian, Alaska Native, Pacific Islander) or multiracial", "Prefer not to say"],
                        help="Risk of high blood sugar differs between groups at the same weight and age. Without this, the tool "
                             "underestimates risk for some groups (for example Black and Asian adults). "
                             "Categories follow CDC NHANES; people of African or Caribbean descent are counted as Black.")
    st.subheader("Body size")
    unit = st.radio("Units", ["Feet / pounds", "Centimeters / kilograms"], horizontal=True)
    c1, c2 = st.columns(2)
    if unit.startswith("Feet"):
        ft = c1.number_input("Height (feet)", 4, 7, 5); inch = c1.number_input("and inches", 0, 11, 6)
        lb = c2.number_input("Weight (pounds)", 70, 600, 170)
        bmi = 703 * lb / (12 * ft + inch) ** 2
    else:
        cm = c1.number_input("Height (cm)", 120, 220, 168); kg = c2.number_input("Weight (kg)", 30, 300, 77)
        bmi = kg / (cm / 100) ** 2
    st.subheader("Health history")
    c1, c2 = st.columns(2)
    hbp = c1.checkbox("A doctor told me I have high blood pressure")
    hch = c1.checkbox("A doctor told me I have high cholesterol")
    fam = c1.checkbox("A parent, brother or sister has diabetes")
    gest = c2.checkbox("I had diabetes during a pregnancy") if sex == "Female" else False
    stroke = c2.checkbox("I have had a stroke")
    heart = c2.checkbox("I have heart disease or had a heart attack")
    smoker = c2.checkbox("I have smoked at least 100 cigarettes in my life")
    st.subheader("Lifestyle and background")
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
    go = st.form_submit_button("See my result", type="primary")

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
    tv = model["validation"]["tiers"]
    st.divider()
    st.subheader("Your result")
    c1, c2 = st.columns([1, 2])
    c1.metric("Estimated chance of an A1C of 5.7%+", f"{p:.0%}")
    c1.caption(f"Body mass index: {bmi:.1f}")
    if tier == "high":
        c2.error("**Higher risk.** We recommend asking your doctor for an **A1C blood test** soon.")
    elif tier == "moderate":
        c2.warning("**Moderate risk.** Consider asking your doctor for an **A1C blood test** at your next visit.")
    else:
        c2.success("**Lower risk.** A blood test is less likely to find a problem now. Keep healthy habits and recheck in a few years.")
    obs = tv[tier]["observed"]
    if obs is not None:
        c2.caption(f"In a national sample (NHANES 2017-2018), about {obs:.0%} of adults in this risk group had an A1C of 5.7% or higher.")

    score = cdc_score(age, int(sex == "Male"), int(gest), int(fam), int(hbp), active, bmi, race == "Non-Hispanic Asian")
    st.caption(f"For comparison, your score on the CDC/ADA Prediabetes Risk Test would be {score} of 10 "
               f"({'high risk' if score >= 5 else 'lower risk'}; 5 or more is high risk).")

    st.subheader("What drives your estimate")
    names = ["Race/ethnicity" if f.startswith("Race_") else LABELS[f] for f in model["features"]]
    df = pd.DataFrame({"factor": names, "effect": contrib}).groupby("factor", as_index=False).effect.sum()
    if race == "Prefer not to say":
        df = df[df.factor != "Race/ethnicity"]
    df = df[df.effect.abs() > 0.03].sort_values("effect", ascending=False)
    df["direction"] = np.where(df.effect > 0, "Raises your risk", "Lowers your risk")
    lim = max(0.5, float(df.effect.abs().max()) * 1.1) if len(df) else 1
    ch = alt.Chart(df).mark_bar().encode(
        x=alt.X("effect:Q", title="Effect on your estimate (compared with an average adult)", scale=alt.Scale(domain=[-lim, lim])),
        y=alt.Y("factor:N", sort=list(df.factor), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False, labelFontSize=13)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises your risk", "Lowers your risk"], range=[CRIMSON, GREY]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["factor", "direction"]).properties(height=34 * max(len(df), 3))
    st.altair_chart(ch, width="stretch")
    st.caption("Age, body mass index and blood pressure usually matter most. Things you can change, like weight and activity, lower risk over time.")

with st.expander("How this tool was built and tested"):
    v = model["validation"]
    st.markdown(f"""
- **Data:** CDC's National Health and Nutrition Examination Survey (NHANES), which asks survey questions **and** measures A1C with a blood test.
  Trained on {model['n_train']:,} adults 18+ without diagnosed diabetes (2011-2018).
- **Target:** A1C of 5.7% or higher (prediabetes or undiagnosed diabetes range).
- **Tested on a later survey it had not seen** ({v['train']} for training, {v['test']} for testing, {v['n_test']:,} adults):
  ROC-AUC **{v['roc_auc']:.3f}**. In our analysis this beat the CDC/ADA Prediabetes Risk Test (0.741) and the USPSTF screening rule (0.617),
  and at the same number of blood tests it found more people with high A1C.
- **Why it asks about race or ethnicity:** without it, the model underestimated risk for Black and Asian adults. With it, predictions were
  close to right for every group.
- **Limits:** a screening estimate only; only a blood test (A1C, fasting glucose or glucose tolerance test) can diagnose. A1C can read
  somewhat differently across groups. Not for pregnant people or people already diagnosed with diabetes.
""")

st.caption("DA 591 Group 4: Fancy Kiruok, Izuchukwu Mac-Anthony, Edwin Mutwo · The Catholic University of America · "
           "Model trained on CDC NHANES data · Not medical advice.")
