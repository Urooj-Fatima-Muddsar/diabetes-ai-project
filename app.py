from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="GlucoCompass · Diabetes Risk", page_icon="🧭", layout="wide")

INK, TEAL, AMBER, CORAL = "#14282B", "#0F766E", "#B45309", "#C2410C"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Manrope:wght@400;500;700&display=swap');
.stApp { background: #F5F3EE; color: #14282B; }
.stApp p, .stApp label, .stApp button, .stApp input { font-family: 'Manrope', sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .serif { font-family: 'Fraunces', Georgia, serif !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 3rem; }
.hero { background: linear-gradient(120deg, #0B3B3C 0%, #0F766E 100%); border-radius: 24px;
        padding: 34px 38px; margin-bottom: 18px; position: relative; overflow: hidden; }
.hero::after { content: ""; position: absolute; right: -70px; top: -90px; width: 300px; height: 300px;
        border-radius: 50%; border: 38px solid rgba(255,255,255,.07); }
.hero .name { font-size: 2.5rem; color: #fff; line-height: 1.1; }
.hero .tag { color: #CCEDE7; margin-top: 8px; max-width: 620px; }
div[class*="st-key-card"] { background: #fff; border-radius: 18px; }
.dial { width: 210px; height: 210px; border-radius: 50%; margin: 6px auto 14px; display: grid; place-items: center; }
.dial > div { width: 170px; height: 170px; border-radius: 50%; background: #fff; display: flex;
        flex-direction: column; align-items: center; justify-content: center; }
.dial .num { font-size: 2.7rem; line-height: 1; }
.dial .sub { font-size: .8rem; color: #5B6B6D; margin-top: 6px; }
.tier { text-align: center; font-size: 1.35rem; }
.note { text-align: center; color: #5B6B6D; margin: 6px 0 14px; font-size: .92rem; }
.chip { display: inline-block; padding: 6px 12px; margin: 0 6px 8px 0; border-radius: 999px;
        background: #FFF1E7; color: #9A3412; font-size: .82rem; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)

FEATURE_ORDER = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

AGE_LABELS = {
    1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44",
    6: "45–49", 7: "50–54", 8: "55–59", 9: "60–64", 10: "65–69",
    11: "70–74", 12: "75–79", 13: "80 or older",
}

EDU_LABELS = {
    1: "Never attended / Kindergarten",
    2: "Grades 1–8 (Elementary)",
    3: "Grades 9–11 (Some high school)",
    4: "Grade 12 or GED (High school graduate)",
    5: "College 1–3 years (Some college)",
    6: "College 4+ years (College graduate)",
}

INCOME_LABELS = {
    1: "Less than $10,000", 2: "$10,000–$14,999", 3: "$15,000–$19,999",
    4: "$20,000–$24,999", 5: "$25,000–$34,999", 6: "$35,000–$49,999",
    7: "$50,000–$74,999", 8: "$75,000 or more",
}

GENHLTH_LABELS = {
    1: "1 — Excellent",
    2: "2 — Very Good",
    3: "3 — Good",
    4: "4 — Fair",
    5: "5 — Poor",
}

MODEL_METRICS = pd.DataFrame(
    {
        "Model": [
            "HistGradientBoosting",
            "Random Forest (n=200, depth=12)",
            "Logistic Regression (Scaled)",
        ],
        "Accuracy": [0.7526, 0.7495, 0.7458],
        "ROC-AUC": [0.8299, 0.8286, 0.8232],
    }
)

TOP_FEATURES = pd.DataFrame(
    {
        "Feature": ["GenHlth", "HighBP", "BMI", "Age", "HighChol", "DiffWalk", "HeartDiseaseorAttack"],
        "Relative Importance": [0.31, 0.22, 0.16, 0.12, 0.09, 0.05, 0.05],
    }
).set_index("Feature")


@st.cache_resource
def load_saved_models():
    """Load saved sklearn/joblib models from current or models directory."""
    candidates = {
        "HistGradientBoosting": ["hist_gb_model.joblib", "models/hist_gb_model.joblib", "hgb_model.pkl"],
        "Random Forest": ["rf_model.joblib", "models/rf_model.joblib", "random_forest_model.pkl"],
        "Logistic Regression": [
            "logistic_regression_pipeline.joblib",
            "models/logistic_regression_pipeline.joblib",
            "logreg_model.joblib",
            "logistic_regression_model.pkl",
        ],
    }
    loaded = {}
    for name, files in candidates.items():
        for path in files:
            if Path(path).exists():
                try:
                    loaded[name] = joblib.load(path)
                    break
                except Exception as exc:
                    st.error(f"Error loading {name} ({path}): {exc}")
                    continue
    return loaded


def calculate_bmi_from_feet(height_feet: float, weight_kg: float) -> float:
    height_meters = height_feet * 0.3048
    if height_meters <= 0:
        return 25.0
    return round(weight_kg / (height_meters ** 2), 1)


def fallback_probability(row: dict, model_choice: str) -> float:
    """Fallback risk score aligned with key BRFSS risk drivers if no saved model is found."""
    score = -1.65
    score += 0.36 * (row["GenHlth"] - 1)
    score += 0.68 * row["HighBP"]
    score += 0.45 * row["HighChol"]
    score += 0.045 * np.clip(row["BMI"] - 24, -5, 25)
    score += 0.07 * (row["Age"] - 1)
    score += 0.35 * row["DiffWalk"]
    score += 0.32 * row["HeartDiseaseorAttack"]
    score += 0.22 * row["Stroke"]
    score -= 0.14 * row["PhysActivity"]
    score -= 0.08 * row["Veggies"]
    score -= 0.06 * row["Fruits"]
    score -= 0.04 * (row["Income"] - 4)

    if model_choice == "Random Forest":
        score *= 0.98
    elif model_choice == "Logistic Regression":
        score *= 0.95

    prob = 1.0 / (1.0 + np.exp(-score))
    return float(np.clip(prob, 0.03, 0.97))


def predict_risk(df_input: pd.DataFrame, model_choice: str, loaded_models: dict) -> float:
    model = loaded_models.get(model_choice)
    if model is not None:
        try:
            if hasattr(model, "predict_proba"):
                return float(model.predict_proba(df_input)[0][1])
            pred = float(model.predict(df_input)[0])
            return float(np.clip(pred, 0.0, 1.0))
        except Exception as exc:
            st.warning(f"Saved model prediction fallback used ({exc}).")
    return fallback_probability(df_input.iloc[0].to_dict(), model_choice)


def flag_chips(row: dict) -> list[str]:
    checks = [
        (row["GenHlth"] >= 4, "Fair or poor general health"),
        (row["HighBP"] == 1, "High blood pressure"),
        (row["BMI"] >= 30, f"BMI {row['BMI']:.1f}"),
        (row["Age"] >= 8, f"Age {AGE_LABELS[row['Age']]}"),
        (row["HighChol"] == 1, "High cholesterol"),
        (row["DiffWalk"] == 1, "Difficulty walking"),
        (row["HeartDiseaseorAttack"] == 1, "Heart disease history"),
        (row["Stroke"] == 1, "Stroke history"),
    ]
    return [label for hit, label in checks if hit]


def risk_tier(prob: float):
    if prob >= 0.60:
        return "Higher risk pattern", CORAL, "Several risk indicators stand out. Please consider speaking with a healthcare professional."
    if prob >= 0.35:
        return "Moderate risk pattern", AMBER, "Some risk signals are present. A preventive check-up is worthwhile."
    return "Lower risk pattern", TEAL, "Your answers match a lower relative risk in this screening model."


def yes_no(col, label: str, default: bool = False) -> int:
    return int(col.toggle(label, value=default))


def bar_chart(df, x, y, fmt, domain=None):
    scale = alt.Scale(domain=domain, zero=False) if domain else alt.Scale()
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X(f"{x}:Q", scale=scale, title=None, axis=None),
    )
    marks = base.mark_point(filled=True, size=160, color=TEAL) if domain else base.mark_bar(color=TEAL, cornerRadiusEnd=5)
    text = base.mark_text(align="left", dx=10, color=INK).encode(text=alt.Text(f"{x}:Q", format=fmt))
    st.altair_chart((marks + text).properties(height=alt.Step(38)), use_container_width=True)


st.markdown(
    '<div class="hero"><div class="name serif">🧭 GlucoCompass</div>'
    '<div class="tag">Find your bearings on diabetes risk. Answer a few questions and watch your '
    'estimate update as you go.</div></div>',
    unsafe_allow_html=True,
)

loaded_models = load_saved_models()

tab_predict, tab_whatif, tab_insights = st.tabs(["Your check-in", "What-if lab", "Under the hood"])

with tab_predict:
    col_form, col_result = st.columns([1.6, 1.0], gap="large")

    with col_form:
        with st.container(border=True, key="card_body"):
            st.subheader("About you")
            c1, c2 = st.columns(2)
            age = c1.selectbox("Age group", list(AGE_LABELS), format_func=AGE_LABELS.get, index=5)
            sex_label = c2.selectbox("Sex", ["Female", "Male"])

            calc_bmi_toggle = st.toggle("Calculate BMI from height (ft) and weight (kg)", value=True)
            if calc_bmi_toggle:
                b1, b2 = st.columns(2)
                height_ft = b1.number_input("Height (ft)", min_value=3.5, max_value=7.5, value=5.4, step=0.1)
                weight_kg = b2.number_input("Weight (kg)", min_value=30.0, max_value=220.0, value=65.0, step=0.5)
                bmi = calculate_bmi_from_feet(height_ft, weight_kg)
                st.caption(f"Calculated BMI: **{bmi:.1f}** (from {height_ft:.1f} ft and {weight_kg:.1f} kg)")
            else:
                bmi = float(st.number_input("BMI", min_value=10.0, max_value=95.0, value=26.5, step=0.1))

            e1, e2 = st.columns(2)
            education = e1.selectbox("Education", list(EDU_LABELS), format_func=EDU_LABELS.get, index=4)
            income = e2.selectbox("Household income", list(INCOME_LABELS), format_func=INCOME_LABELS.get, index=5)

        with st.container(border=True, key="card_medical"):
            st.subheader("Medical history")
            m1, m2 = st.columns(2)
            high_bp = yes_no(m1, "High blood pressure")
            high_chol = yes_no(m2, "High cholesterol")
            stroke = yes_no(m1, "Ever had a stroke")
            heart_disease = yes_no(m2, "Heart disease or attack")
            diff_walk = yes_no(m1, "Difficulty walking")
            chol_check = yes_no(m2, "Cholesterol checked in last 5 years", True)

        with st.container(border=True, key="card_life"):
            st.subheader("Daily habits")
            l1, l2 = st.columns(2)
            phys_activity = yes_no(l1, "Physically active (past 30 days)", True)
            smoker = yes_no(l2, "Smoked 100+ cigarettes ever")
            fruits = yes_no(l1, "Eat fruit daily", True)
            veggies = yes_no(l2, "Eat vegetables daily", True)
            heavy_alcohol = yes_no(l1, "Heavy alcohol use")

        with st.container(border=True, key="card_health"):
            st.subheader("How you feel and access to care")
            gen_hlth = st.select_slider(
                "General health", options=list(GENHLTH_LABELS),
                format_func=lambda k: GENHLTH_LABELS[k].split("— ")[1], value=3,
            )
            g1, g2 = st.columns(2)
            ment_hlth = g1.slider("Poor mental health days (past 30)", 0, 30, 2)
            phys_hlth = g2.slider("Poor physical health days (past 30)", 0, 30, 2)
            any_healthcare = yes_no(g1, "Have healthcare coverage", True)
            no_doc_cost = yes_no(g2, "Skipped a doctor due to cost")

        predict_clicked = st.button("Predict Diabetes Risk", type="primary", use_container_width=True)

    current_record = dict(zip(FEATURE_ORDER, [
        high_bp, high_chol, chol_check, bmi, smoker, stroke, heart_disease, phys_activity,
        fruits, veggies, heavy_alcohol, any_healthcare, no_doc_cost, gen_hlth, ment_hlth,
        phys_hlth, diff_walk, 1 if sex_label == "Male" else 0, age, education, income,
    ]))

    with col_result:
        with st.container(border=True, key="card_result"):
            model_choice = st.selectbox(
                "Model", ["HistGradientBoosting", "Random Forest", "Logistic Regression"]
            )

            if "active_record" not in st.session_state:
                st.session_state.active_record = current_record
                st.session_state.active_model = model_choice
                st.session_state.active_prob = predict_risk(
                    pd.DataFrame([current_record])[FEATURE_ORDER], model_choice, loaded_models
                )
                st.session_state.has_predicted = False

            if predict_clicked or model_choice != st.session_state.active_model:
                st.session_state.active_record = current_record
                st.session_state.active_model = model_choice
                st.session_state.active_prob = predict_risk(
                    pd.DataFrame([current_record])[FEATURE_ORDER], model_choice, loaded_models
                )
                if predict_clicked:
                    st.session_state.has_predicted = True

            record = st.session_state.active_record
            prob = st.session_state.active_prob

            if st.session_state.has_predicted:
                st.success("Prediction updated for your submitted inputs.")
            else:
                st.caption("Showing initial sample estimate. Adjust inputs and click **Predict Diabetes Risk**.")

            tier, color, note = risk_tier(prob)
            st.markdown(
                f'<div class="dial" style="background:conic-gradient({color} {prob*360:.1f}deg,#E8E4DA 0)">'
                f'<div><div class="num serif">{prob*100:.1f}%</div><div class="sub">model estimate</div></div></div>'
                f'<div class="tier serif" style="color:{color}">{tier}</div><div class="note">{note}</div>',
                unsafe_allow_html=True,
            )
            if model_choice not in loaded_models:
                st.warning("Demo mode: no saved model file found, so this uses a hand-set formula, not a trained model.")

            flags = flag_chips(record)
            st.markdown("**Notable inputs**")
            if flags:
                st.markdown("".join(f'<span class="chip">{f}</span>' for f in flags), unsafe_allow_html=True)
            else:
                st.caption("No major risk flags.")

            source = model_choice if model_choice in loaded_models else "Demo formula"
            report = "\n".join(
                ["GlucoCompass screening summary", f"Source: {source}",
                 f"Estimate: {prob*100:.1f}% ({tier})", f"Notable inputs: {', '.join(flags) or 'none'}", "",
                 "Inputs:"] + [f"  {k}: {v}" for k, v in record.items()]
                + ["", "Educational demonstration only. Not a medical diagnosis."]
            )
            st.download_button("Download summary", report, "glucocompass_summary.txt", use_container_width=True)

        st.caption(
            "Educational screening demo, not a diagnosis. The training data is balanced 50/50, so the "
            "percentage is not your real-world probability of having diabetes."
        )

with tab_whatif:
    st.subheader("What-if lab")
    st.write("Change a few things and see how the estimate responds, starting from your check-in answers.")
    left, right = st.columns([1.2, 1.0], gap="large")
    base_record = st.session_state.get("active_record", current_record)
    active_model_name = st.session_state.get("active_model", "HistGradientBoosting")
    base_prob = st.session_state.get(
        "active_prob",
        predict_risk(pd.DataFrame([base_record])[FEATURE_ORDER], active_model_name, loaded_models),
    )
    scenario = dict(base_record)
    with left:
        with st.container(border=True, key="card_whatif"):
            scenario["BMI"] = st.slider(
                "Scenario BMI", 10.0, 95.0, float(base_record["BMI"]), 0.1, key=f"wi_bmi_{base_record['BMI']}"
            )
            for feature, label in [
                ("PhysActivity", "Be physically active"),
                ("Fruits", "Eat fruit daily"),
                ("Veggies", "Eat vegetables daily"),
            ]:
                if base_record[feature]:
                    st.caption(f"✓ {label}: already in your profile")
                elif st.toggle(label, key=f"wi_{feature}"):
                    scenario[feature] = 1
    new_prob = predict_risk(pd.DataFrame([scenario])[FEATURE_ORDER], active_model_name, loaded_models)
    with right:
        with st.container(border=True, key="card_compare"):
            a, b = st.columns(2)
            a.metric("Now", f"{base_prob*100:.1f}%")
            diff = (new_prob - base_prob) * 100
            b.metric("Scenario", f"{new_prob*100:.1f}%",
                     delta=f"{diff:+.1f} points" if abs(diff) >= 0.05 else None, delta_color="inverse")
            st.caption(
                "This shows how the model reacts to different inputs. It does not prove that a change "
                "would lower your own risk by this amount."
            )

with tab_insights:
    st.subheader("Under the hood")
    k1, k2, k3, k4 = st.columns(4)
    for col, key, label, value in [
        (k1, "card_k1", "Records", "70,692"), (k2, "card_k2", "Features", "21"),
        (k3, "card_k3", "Class balance", "50 / 50"), (k4, "card_k4", "Best ROC-AUC", "0.8299"),
    ]:
        with col.container(border=True, key=key):
            st.metric(label, value)

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True, key="card_models"):
            st.markdown("**ROC-AUC by model** (80/20 stratified split, zoomed scale)")
            bar_chart(MODEL_METRICS, "ROC-AUC", "Model", ".4f", domain=[0.80, 0.84])
            st.dataframe(MODEL_METRICS, use_container_width=True, hide_index=True)
    with right:
        with st.container(border=True, key="card_features"):
            st.markdown("**Key risk indicators** (relative importance)")
            bar_chart(TOP_FEATURES.reset_index(), "Relative Importance", "Feature", ".0%")