# Diabetes Risk Classification & Streamlit Web App

An end-to-end machine learning project that predicts diabetes risk using 21 health and lifestyle indicators from the **BRFSS 2015** dataset (253,680 original records → 70,692 balanced records after removing prediabetes entries and balancing classes, with target `Diabetes_binary`), paired with an interactive **Streamlit** frontend (`app.py`) for real-time risk screening and model exploration.

> **Disclaimer:** This application is built for educational and preliminary screening purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.

---

## Project Overview

- **Dataset:** BRFSS 2015 Diabetes Health Indicators (253,680 original records → 70,692 balanced records, 21 health & lifestyle features, target: `Diabetes_binary`)
- **Train/Test Split:** Stratified 80% training and 20% testing split (`random_state=42`)
- **Models Evaluated:**
  - **Logistic Regression Pipeline** (`logistic_regression_pipeline.joblib`)
  - **Random Forest Classifier** (`rf_model.joblib`, compressed for GitHub)
  - **HistGradientBoosting Classifier** (`hist_gb_model.joblib`)
- **Frontend:** Interactive Streamlit web application (`app.py`) for user input, risk prediction, model comparison, and evaluation visuals.

---

## Repository Structure

```text
├── app.py                              # Streamlit web application
├── diabetes_classification.ipynb       # Data exploration, preprocessing, training & evaluation notebook
├── logistic_regression_pipeline.joblib # Saved Logistic Regression pipeline
├── rf_model.joblib                     # Compressed Random Forest model
├── hist_gb_model.joblib                # Saved HistGradientBoosting model
├── requirements.txt                    # Python dependencies for local & cloud deployment
└── README.md                           # Project documentation

## Clone the repository:git clone https://github.com/Urooj-Fatima-Muddsar/diabetes-ai-project.git
cd diabetes-ai-project

---

## Install dependencies:

Bash
pip install -r requirements.txt

---

## Start the Streamlit app:

Bash
streamlit run app.py

---
## Deployment
The app is deployed on Streamlit Community Cloud directly from this GitHub repository with app.py as the main entry point:

Live App URL: https://diabetes-ai-project-dmnafl2applagunk47y7jiw.streamlit.app/

---

## Limitations & Responsible AI
Based on self-reported survey data, which may carry reporting bias or demographic imbalance.

Model outputs represent statistical risk screening and should not replace clinical diagnosis or medical consultation.

---

## Team Members

Laiba Bintay Naeem
Urooj Fatima Muddsar
Aayla Zahid