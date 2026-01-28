import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Smart Loan Approval System",
    layout="wide"
)

# --------------------------------------------------
# TITLE & DESCRIPTION
# --------------------------------------------------
st.title("🎯 Smart Loan Approval System – Stacking Model")

st.markdown("""
This system uses a **Stacking Ensemble Machine Learning model** to predict whether a loan
will be approved by combining multiple ML models for better decision making.
""")

# --------------------------------------------------
# LOAD & PREPROCESS DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("loan.csv")

    # Handle missing values
    df['Credit_History'].fillna(0, inplace=True)
    df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
    df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median(), inplace=True)
    df['Self_Employed'].fillna('No', inplace=True)

    # Encode categorical columns
    df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})
    df['Self_Employed'] = df['Self_Employed'].map({'Yes': 1, 'No': 0})
    df['Property_Area'] = df['Property_Area'].map({
        'Rural': 0,
        'Semiurban': 1,
        'Urban': 2
    })

    features = [
        'ApplicantIncome',
        'CoapplicantIncome',
        'LoanAmount',
        'Loan_Amount_Term',
        'Credit_History',
        'Self_Employed',
        'Property_Area'
    ]

    X = df[features]
    y = df['Loan_Status']

    return X, y

X, y = load_data()

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

base_models = [
    ('lr', LogisticRegression(max_iter=1000)),
    ('dt', DecisionTreeClassifier()),
    ('rf', RandomForestClassifier())
]

stacking_model = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression()
)

stacking_model.fit(X_train, y_train)

# --------------------------------------------------
# SIDEBAR INPUTS
# --------------------------------------------------
st.sidebar.header("📝 Applicant Details")

applicant_income = st.sidebar.number_input(
    "Applicant Income", min_value=0, value=5000
)

coapplicant_income = st.sidebar.number_input(
    "Co-Applicant Income", min_value=0, value=2000
)

loan_amount = st.sidebar.number_input(
    "Loan Amount", min_value=0, value=150
)

loan_amount_term = st.sidebar.number_input(
    "Loan Amount Term (Months)", min_value=12, max_value=480, value=360
)

credit_history = st.sidebar.radio("Credit History", ["Yes", "No"])
employment_status = st.sidebar.selectbox(
    "Employment Status", ["Salaried", "Self-Employed"]
)

property_area = st.sidebar.selectbox(
    "Property Area", ["Urban", "Semiurban", "Rural"]
)

# Encode inputs
credit_history_val = 1 if credit_history == "Yes" else 0
employment_val = 1 if employment_status == "Self-Employed" else 0
property_map = {"Rural": 0, "Semiurban": 1, "Urban": 2}
property_val = property_map[property_area]

# --------------------------------------------------
# MODEL ARCHITECTURE DISPLAY
# --------------------------------------------------
st.subheader("🧩 Stacking Model Architecture")

st.markdown("""
**Base Models Used**
- Logistic Regression  
- Decision Tree  
- Random Forest  

**Meta Model Used**
- Logistic Regression  

📌 Base model predictions are combined and passed to the meta-model
to make the final decision.
""")

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
st.markdown("---")
if st.button("🔘 Check Loan Eligibility (Stacking Model)"):

    user_data = np.array([[ 
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_amount_term,
        credit_history_val,
        employment_val,
        property_val
    ]])

    user_data_scaled = scaler.transform(user_data)

    # Base predictions
    lr_pred = stacking_model.named_estimators_['lr'].predict(user_data_scaled)[0]
    dt_pred = stacking_model.named_estimators_['dt'].predict(user_data_scaled)[0]
    rf_pred = stacking_model.named_estimators_['rf'].predict(user_data_scaled)[0]

    final_pred = stacking_model.predict(user_data_scaled)[0]
    confidence = stacking_model.predict_proba(user_data_scaled)[0][final_pred] * 100

    # --------------------------------------------------
    # OUTPUT
    # --------------------------------------------------
    st.subheader("📌 Prediction Result")

    if final_pred == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.subheader("📊 Base Model Predictions")
    st.write(f"**Logistic Regression:** {'Approved' if lr_pred else 'Rejected'}")
    st.write(f"**Decision Tree:** {'Approved' if dt_pred else 'Rejected'}")
    st.write(f"**Random Forest:** {'Approved' if rf_pred else 'Rejected'}")

    st.subheader("🧠 Final Stacking Decision")
    st.write(f"📈 **Confidence Score:** {confidence:.2f}%")

    st.subheader("💼 Business Explanation")

    if final_pred == 1:
        st.info(
            "Based on income level, credit history, loan amount, and combined predictions "
            "from multiple machine learning models, the applicant is likely to repay the loan. "
            "Therefore, the stacking model predicts **loan approval**."
        )
    else:
        st.info(
            "Based on income level, credit history, loan amount, and combined predictions "
            "from multiple machine learning models, the applicant shows higher repayment risk. "
            "Therefore, the stacking model predicts **loan rejection**."
        )
