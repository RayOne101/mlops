import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Churn Prediction")
st.title("Customer Churn Prediction")
st.write("Enter customer features to predict churn via FastAPI.")

try:
    res = requests.get(f"{API_URL}/docs", timeout=2)
    if res.status_code == 200:
        st.sidebar.success("API status: Online")
    else:
        st.sidebar.error("API status: Offline")
except requests.RequestException:
    st.sidebar.error("API status: Offline")

with st.form("predict_form"):
    credit_score = st.number_input("CreditScore", min_value=300, max_value=900, value=650, step=1)
    geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.number_input("Age", min_value=18, max_value=100, value=38, step=1)
    tenure = st.number_input("Tenure", min_value=0, max_value=10, value=5, step=1)
    balance = st.number_input("Balance", min_value=0.0, max_value=300000.0, value=60000.0, step=100.0)
    num_of_products = st.number_input("NumOfProducts", min_value=1, max_value=4, value=1, step=1)
    has_cr_card = st.selectbox("HasCrCard", [1, 0])
    is_active_member = st.selectbox("IsActiveMember", [1, 0])
    estimated_salary = st.number_input("EstimatedSalary", min_value=0.0, max_value=300000.0, value=50000.0, step=100.0)
    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "CreditScore": int(credit_score),
        "Geography": geography,
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_of_products),
        "HasCrCard": int(has_cr_card),
        "IsActiveMember": int(is_active_member),
        "EstimatedSalary": float(estimated_salary),
    }
    try:
        with st.spinner("Calling API..."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        if response.status_code == 200:
            pred = response.json().get("prediction")
            label = "Churn probable" if pred == 1 else "Client fidèle"
            st.success(f"{label} (prediction = {pred})")
            st.metric(label="Prediction", value=pred)
        elif response.status_code == 422:
            st.error(f"Validation error (422): {response.text}")
        else:
            st.error(f"API error ({response.status_code}): {response.text}")
    except requests.ConnectionError:
        st.error("API unreachable: could not connect to http://127.0.0.1:8000.")
    except requests.RequestException as exc:
        st.error(f"Request failed: {exc}")
