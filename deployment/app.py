from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "deployment" / "best_model.pkl"

st.set_page_config(page_title="Wellness Tourism Purchase Predictor", page_icon="🌿", layout="centered")
st.title("🌿 Wellness Tourism Package")
st.subheader("Customer purchase likelihood")
st.write("Enter customer and sales-interaction details to estimate purchase propensity.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model file is missing. Run the GitHub Actions training pipeline first.")
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()
with st.form("customer_form"):
    a,b = st.columns(2)
    age = a.number_input("Age", min_value=18, max_value=100, value=35)
    contact = b.selectbox("Type of contact", ["Company Invited", "Self Enquiry"])
    city = a.selectbox("City tier", [1,2,3], index=1)
    occupation = b.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = a.selectbox("Gender", ["Male", "Female"])
    visitors = b.number_input("People visiting", min_value=1, max_value=20, value=2)
    duration = a.number_input("Pitch duration (minutes)", min_value=0.0, max_value=120.0, value=10.0)
    followups = b.number_input("Number of follow-ups", min_value=0, max_value=20, value=3)
    product = a.selectbox("Product pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    stars = b.selectbox("Preferred property stars", [3,4,5], index=0)
    marital = a.selectbox("Marital status", ["Single", "Married", "Divorced"])
    trips = b.number_input("Trips per year", min_value=0.0, max_value=30.0, value=3.0)
    passport = a.selectbox("Has passport", [0,1], format_func=lambda x: "Yes" if x else "No")
    owncar = b.selectbox("Owns a car", [0,1], format_func=lambda x: "Yes" if x else "No")
    children = a.number_input("Children below age 5", min_value=0, max_value=10, value=0)
    pitch_score = b.selectbox("Pitch satisfaction (1-5)", [1,2,3,4,5], index=3)
    designation = a.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    income = b.number_input("Monthly income", min_value=0.0, max_value=1000000.0, value=25000.0, step=1000.0)
    submitted = st.form_submit_button("Predict purchase likelihood", type="primary")

if submitted:
    row = pd.DataFrame([{
        "Age":age, "TypeofContact":contact, "CityTier":city, "DurationOfPitch":duration,
        "Occupation":occupation, "Gender":gender, "NumberOfPersonVisiting":visitors,
        "NumberOfFollowups":followups, "ProductPitched":product,
        "PreferredPropertyStar":stars, "MaritalStatus":marital, "NumberOfTrips":trips,
        "Passport":passport, "PitchSatisfactionScore":pitch_score, "OwnCar":owncar,
        "NumberOfChildrenVisiting":children, "Designation":designation, "MonthlyIncome":income
    }])
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0,1])
    st.metric("Estimated purchase probability", f"{probability:.1%}")
    if prediction:
        st.success("Prediction: Likely to purchase — prioritize a relevant, personalized follow-up.")
    else:
        st.info("Prediction: Less likely to purchase — consider a suitable nurture strategy.")
    st.caption("This is a model estimate, not a guarantee. Use it to support—not replace—marketing judgment.")
