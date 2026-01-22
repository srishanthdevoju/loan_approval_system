import streamlit as st
import numpy as np
import joblib
from pathlib import Path

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(
    page_title="Smart Loan Approval System",
    layout="centered"
)

# ======================================
# TITLE & DESCRIPTION
# ======================================
st.title("🏦 Smart Loan Approval System")
st.write(
    "This system uses Support Vector Machines to predict loan approval."
)

# ======================================
# LOAD MODELS & SCALER
# ======================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

linear_model = joblib.load(MODEL_DIR / "svm_linear.pkl")
poly_model   = joblib.load(MODEL_DIR / "svm_poly.pkl")
rbf_model    = joblib.load(MODEL_DIR / "svm_rbf.pkl")
scaler       = joblib.load(MODEL_DIR / "scaler.pkl")

# ======================================
# SIDEBAR – APPLICANT DETAILS
# ======================================
st.sidebar.header("Applicant Details")

income = st.sidebar.number_input(
    "Applicant Income", min_value=0, step=100
)

loan_amount = st.sidebar.number_input(
    "Loan Amount", min_value=0, step=100
)

credit_history = st.sidebar.radio(
    "Credit History", ["Yes", "No"]
)

employment_status = st.sidebar.selectbox(
    "Employment Status",
    ["Employed", "Self-Employed", "Unemployed"]
)

property_area = st.sidebar.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)

# ======================================
# ENCODING (MUST MATCH TRAINING)
# ======================================
credit_val = 1 if credit_history == "Yes" else 0

emp_map = {
    "Employed": 0,
    "Self-Employed": 1,
    "Unemployed": 0
}

property_map = {
    "Urban": 2,
    "Semiurban": 1,
    "Rural": 0
}

# Order MUST match training:
# ApplicantIncome, LoanAmount, Credit_History, Self_Employed, Property_Area
X_user = np.array([[
    income,
    loan_amount,
    credit_val,
    emp_map[employment_status],
    property_map[property_area]
]])

X_user_scaled = scaler.transform(X_user)

# ======================================
# MODEL SELECTION
# ======================================
st.subheader("⚙️ Select SVM Kernel")

kernel_choice = st.radio(
    "Choose Kernel",
    ["Linear SVM", "Polynomial SVM", "RBF SVM"]
)

model_map = {
    "Linear SVM": linear_model,
    "Polynomial SVM": poly_model,
    "RBF SVM": rbf_model
}

model = model_map[kernel_choice]

# ======================================
# PREDICTION
# ======================================
if st.button("✅ Check Loan Eligibility"):

    prediction = model.predict(X_user_scaled)[0]
    confidence = np.max(model.predict_proba(X_user_scaled)) * 100

    st.subheader("📊 Loan Decision")

    if prediction == 1:
        st.success("✅ Loan Approved")
        decision_text = "likely"
    else:
        st.error("❌ Loan Rejected")
        decision_text = "unlikely"

    st.info(f"Kernel Used: {kernel_choice}")
    st.info(f"Model Confidence: {confidence:.2f}%")

    # ======================================
    # BUSINESS EXPLANATION
    # ======================================
    st.subheader("💼 Business Explanation")
    st.write(
        f"Based on credit history and income pattern, "
        f"the applicant is {decision_text} to repay the loan."
    )
