import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Pass Prediction", page_icon="🎓", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.title("🎓 Student Pass Prediction")
st.write("Enter the student's information to estimate the probability of passing.")

with st.form("prediction_form"):
    st.subheader("Student information")

    attendance_pct = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=80.0, step=0.1)
    study_hours_week = st.number_input("Study hours per week", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
    assignment_avg = st.number_input("Assignment average", min_value=0.0, max_value=100.0, value=60.0, step=0.1)
    mid_exam_mark = st.number_input("Mid-exam mark", min_value=0, max_value=100, value=50, step=1)
    lab_hours_week = st.number_input("Lab hours per week", min_value=0.0, max_value=100.0, value=5.0, step=0.5)

    part_time_job = st.selectbox("Part-time job", ["Yes", "No"])
    internet_access = st.selectbox("Internet access", ["Yes", "No"])

    distance_km = st.number_input("Distance from campus (km)", min_value=0.0, max_value=500.0, value=10.0, step=0.5)
    al_stream = st.selectbox(
        "A/L stream",
        ["Technology", "Commerce", "Arts", "Biological Science", "Physical Science"]
    )
    sleep_hours = st.number_input("Sleep hours", min_value=0.0, max_value=24.0, value=7.0, step=0.5)

    submitted = st.form_submit_button("Predict result")

if submitted:
    input_df = pd.DataFrame([{
        "attendance_pct": attendance_pct,
        "study_hours_week": study_hours_week,
        "assignment_avg": assignment_avg,
        "mid_exam_mark": mid_exam_mark,
        "lab_hours_week": lab_hours_week,
        "part_time_job": part_time_job,
        "internet_access": internet_access,
        "distance_km": distance_km,
        "al_stream": al_stream,
        "sleep_hours": sleep_hours
    }])

    prediction = int(model.predict(input_df)[0])
    pass_probability = float(model.predict_proba(input_df)[0, 1])

    st.subheader("Prediction")
    if prediction == 1:
        st.success("Predicted result: PASS")
    else:
        st.error("Predicted result: FAIL")

    st.metric("Probability of passing", f"{pass_probability:.2%}")
    st.progress(pass_probability)
