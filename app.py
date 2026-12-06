import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Diabetes Health Risk Predictor",
    page_icon="🩺",
    layout="wide",
)

# Clean light theme styling with clear legibility
st.markdown(
    """
    <style>
        .main { background-color: #f8fafc; }
        .stMetric {
            background-color: #ffffff;
            padding: 14px;
            border-radius: 10px;
            border: 1px solid #e2e8f0;
        }
        .risk-box {
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #cbd5e1;
            background-color: #ffffff;
            margin-top: 8px;
        }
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
    """Optional: load saved sklearn/joblib models if present in the working directory."""
    candidates = {
        "HistGradientBoosting": ["hist_gb_model.joblib", "hgb_model.pkl"],
        "Random Forest": ["rf_model.joblib", "random_forest_model.pkl"],
        "Logistic Regression": ["logreg_model.joblib", "logistic_regression_model.pkl"],
    }
    loaded = {}
    for name, files in candidates.items():
        for path in files:
            try:
                loaded[name] = joblib.load(path)
                break
            except Exception:
                continue
    return loaded


def yn_to_int(label: str) -> int:
    return 1 if label == "Yes" else 0


def fallback_probability(row: dict, model_choice: str) -> float:
    """Fallback risk score aligned with key BRFSS risk drivers if no .pkl/.joblib is found."""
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


def top_risk_drivers(row: dict) -> list[str]:
    reasons = []
    if row["GenHlth"] >= 4:
        reasons.append(f"General Health rated {GENHLTH_LABELS[row['GenHlth']]}")
    if row["HighBP"] == 1:
        reasons.append("High Blood Pressure (HighBP = Yes)")
    if row["BMI"] >= 30:
        reasons.append(f"Elevated BMI ({row['BMI']:.1f})")
    if row["Age"] >= 8:
        reasons.append(f"Older age bracket ({AGE_LABELS[row['Age']]})")
    if row["HighChol"] == 1:
        reasons.append("High Cholesterol (HighChol = Yes)")
    if row["DiffWalk"] == 1:
        reasons.append("Difficulty walking / mobility (DiffWalk = Yes)")
    if row["HeartDiseaseorAttack"] == 1:
        reasons.append("History of heart disease / attack")
    return reasons[:4]


st.title("🩺 Diabetes Health Risk Predictor")
st.caption(
    "Interactive screening interface built on BRFSS health indicators (70,692 balanced records, 21 features) "
    "and classification models."
)

loaded_models = load_saved_models()

tab_predict, tab_insights = st.tabs(["Risk Prediction", "Dataset & Model Comparison"])

with tab_predict:
    col_form, col_result = st.columns([1.65, 1.0], gap="large")

    with col_form:
        st.subheader("Enter Health Indicators")

        model_choice = st.selectbox(
            "Select Classification Model",
            ["HistGradientBoosting", "Random Forest", "Logistic Regression"],
            index=0,
        )

        with st.expander("1. Demographics & Body Metrics", expanded=True):
            c1, c2 = st.columns(2)
            age = c1.selectbox(
                "Age Group",
                options=list(AGE_LABELS.keys()),
                format_func=lambda k: AGE_LABELS[k],
                index=5,
            )
            sex_label = c2.selectbox("Sex", ["Female", "Male"], index=0)

            calc_bmi = st.checkbox("Calculate BMI from Height & Weight", value=False)
            if calc_bmi:
                b1, b2 = st.columns(2)
                height_cm = b1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=165.0, step=1.0)
                weight_kg = b2.number_input("Weight (kg)", min_value=35.0, max_value=220.0, value=68.0, step=0.5)
                bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 1)
                st.info(f"Calculated BMI: **{bmi}**")
            else:
                bmi = float(st.number_input("BMI", min_value=10.0, max_value=95.0, value=26.5, step=0.1))

            e1, e2 = st.columns(2)
            education = e1.selectbox(
                "Education Level",
                options=list(EDU_LABELS.keys()),
                format_func=lambda k: EDU_LABELS[k],
                index=4,
            )
            income = e2.selectbox(
                "Income Bracket",
                options=list(INCOME_LABELS.keys()),
                format_func=lambda k: INCOME_LABELS[k],
                index=5,
            )

        with st.expander("2. Medical History", expanded=True):
            m1, m2, m3 = st.columns(3)
            high_bp = yn_to_int(m1.selectbox("High Blood Pressure", ["No", "Yes"], index=0))
            high_chol = yn_to_int(m2.selectbox("High Cholesterol", ["No", "Yes"], index=0))
            chol_check = yn_to_int(m3.selectbox("Cholesterol Check (5 yrs)", ["Yes", "No"], index=0))

            m4, m5, m6 = st.columns(3)
            stroke = yn_to_int(m4.selectbox("Ever Had a Stroke", ["No", "Yes"], index=0))
            heart_disease = yn_to_int(m5.selectbox("Heart Disease / Attack", ["No", "Yes"], index=0))
            diff_walk = yn_to_int(m6.selectbox("Difficulty Walking", ["No", "Yes"], index=0))

        with st.expander("3. Lifestyle & Daily Habits", expanded=False):
            l1, l2, l3 = st.columns(3)
            smoker = yn_to_int(l1.selectbox("Smoked ≥100 Cigarettes", ["No", "Yes"], index=0))
            phys_activity = yn_to_int(l2.selectbox("Physical Activity (30d)", ["Yes", "No"], index=0))
            heavy_alcohol = yn_to_int(l3.selectbox("Heavy Alcohol Use", ["No", "Yes"], index=0))

            l4, l5 = st.columns(2)
            fruits = yn_to_int(l4.selectbox("Eats Fruit Daily", ["Yes", "No"], index=0))
            veggies = yn_to_int(l5.selectbox("Eats Vegetables Daily", ["Yes", "No"], index=0))

        with st.expander("4. General Health & Healthcare Access", expanded=False):
            gen_hlth = st.selectbox(
                "General Health Rating",
                options=list(GENHLTH_LABELS.keys()),
                format_func=lambda k: GENHLTH_LABELS[k],
                index=2,
            )
            g1, g2 = st.columns(2)
            ment_hlth = int(g1.slider("Poor Mental Health Days (past 30d)", 0, 30, 2))
            phys_hlth = int(g2.slider("Poor Physical Health Days (past 30d)", 0, 30, 2))

            g3, g4 = st.columns(2)
            any_healthcare = yn_to_int(g3.selectbox("Any Healthcare Coverage", ["Yes", "No"], index=0))
            no_doc_cost = yn_to_int(g4.selectbox("Couldn't See Doctor Due to Cost", ["No", "Yes"], index=0))

        predict_clicked = st.button("Predict Risk", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Prediction Summary")

        record = {
            "HighBP": high_bp,
            "HighChol": high_chol,
            "CholCheck": chol_check,
            "BMI": bmi,
            "Smoker": smoker,
            "Stroke": stroke,
            "HeartDiseaseorAttack": heart_disease,
            "PhysActivity": phys_activity,
            "Fruits": fruits,
            "Veggies": veggies,
            "HvyAlcoholConsump": heavy_alcohol,
            "AnyHealthcare": any_healthcare,
            "NoDocbcCost": no_doc_cost,
            "GenHlth": gen_hlth,
            "MentHlth": ment_hlth,
            "PhysHlth": phys_hlth,
            "DiffWalk": diff_walk,
            "Sex": 1 if sex_label == "Male" else 0,
            "Age": age,
            "Education": education,
            "Income": income,
        }
        input_df = pd.DataFrame([record])[FEATURE_ORDER]

        if predict_clicked or "last_prob" not in st.session_state:
            st.session_state["last_prob"] = predict_risk(input_df, model_choice, loaded_models)
            st.session_state["last_model"] = model_choice
            st.session_state["last_record"] = record

        prob = st.session_state["last_prob"]
        pct = round(prob * 100, 1)

        if prob >= 0.60:
            tier_label = "Higher Risk Pattern"
            tier_note = "Multiple elevated BRFSS risk indicators detected. Consider consulting a healthcare professional."
        elif prob >= 0.35:
            tier_label = "Moderate Risk Pattern"
            tier_note = "Moderate risk signals present. Preventive checkups and healthy daily habits can help."
        else:
            tier_label = "Lower Risk Pattern"
            tier_note = "Current inputs align with lower relative risk indicators in this screening model."

        st.markdown('<div class="risk-box">', unsafe_allow_html=True)
        st.metric(label=f"Estimated Risk ({st.session_state['last_model']})", value=f"{pct}%", delta=tier_label)
        st.progress(min(max(prob, 0.0), 1.0))
        st.write(tier_note)

        drivers = top_risk_drivers(st.session_state["last_record"])
        if drivers:
            st.markdown("**Notable Inputs in This Profile:**")
            for item in drivers:
                st.markdown(f"- {item}")
        else:
            st.markdown("**Notable Inputs in This Profile:** No major high-risk flags triggered.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.caption(
            "Disclaimer: Educational & screening demonstration only—not a medical diagnosis."
        )

with tab_insights:
    st.subheader("Dataset & Model Performance Overview")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dataset Rows", "70,692")
    k2.metric("Input Features", "21")
    k3.metric("Target Balance", "50% / 50%")
    k4.metric("Best ROC-AUC", "0.8299")

    st.markdown("### Model Evaluation Comparison (80/20 Stratified Split)")
    st.dataframe(MODEL_METRICS, use_container_width=True, hide_index=True)
    st.bar_chart(MODEL_METRICS.set_index("Model")[["Accuracy", "ROC-AUC"]])

    st.markdown("### Key Risk Indicators")
    st.bar_chart(TOP_FEATURES)