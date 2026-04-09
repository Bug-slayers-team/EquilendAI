import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
from pymongo import MongoClient
import os
from dotenv import load_dotenv   
load_dotenv()                    

# Earthy / Professional Theme Colors
PRIMARY_COLOR = "#2E7D32" # Forest Green
ACCENT_COLOR = "#5D4037"  # Soil Brown


# LOAD MODEL (Fix for Bug 3)
# -------------------------------
@st.cache_resource
def load_model():
    # Go to project root
    base_dir = os.path.dirname(os.path.dirname(__file__))
    
    model_path = os.path.join(base_dir, "model.pkl")
    
    return joblib.load(model_path)


# -------------------------------
# MONGODB CONNECTION (Fix for Bug 4)
# -------------------------------
@st.cache_resource
def get_db():
    client = MongoClient(os.getenv("MONGO_URI"))
    db = client["equilend"]
    return db["applications"]

collection = get_db()

def main():
    st.set_page_config(page_title="EquiLend AI - Credit Scoring", layout="wide")
    
    st.title("⚖️ EquiLend AI: Transparent Credit Scoring")
    st.markdown("### Assessing creditworthiness through alternative data.")
    st.write("Mongo URI:", os.getenv("MONGO_URI"))  # ✅ DEBUG

    # Sidebar for Navigation
    menu = ["New Application", "Dashboard", "Audit Logs"]
    choice = st.sidebar.selectbox("Navigation", menu)

    if choice == "New Application":
        st.subheader("Manual Loan Application")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            gender = 1 if gender == "Male" else 0
            name = st.text_input("Full Name")
            age = st.number_input("Age", min_value=0, max_value=120)
            income = st.number_input("Monthly Income (₹)", min_value=0)
        
        with col2:
            utility_bill = st.number_input("Average Utility Bill (₹)", min_value=0)
            repayment_history = st.slider("Past Repayment Consistency (%)", 0, 100, 50)

        if st.button("Analyze Risk"):
            # Bug 2 fix : age validation
            if age < 18:
                st.error("Applicant must be at least 18 years old.")
                st.stop()
            
            # LOGICAL ERRORS 1, 2, and 3 are hidden in this block
            with st.spinner('AI Model Calculating...'):
                time.sleep(1) # Simulate processing
                
                # Bug 1 - FIX: DIVISION BY ZERO
                utility_bill = max(utility_bill, 1)

                # Bug 3 - use ML model
                # Placeholder Score Logic
                model = load_model()

                features = pd.DataFrame([{
    "gender": gender,
    "monthly_income": income,
    "utility_bill_average": utility_bill,
    "repayment_history_pct": repayment_history
}])

                prediction = model.predict(features)[0]
                probability = model.predict_proba(features)[0][1]

                risk_level = "Low" if prediction == 1 else "High"
                score = round(probability * 100, 2)
                
                st.success(f"Analysis Complete for {name}")
                st.metric(label="Risk Score (%)", value=score)
                st.write(f"Recommended Decision: **{risk_level} Risk**")

                # ✅ SAVE TO MONGODB HERE (CORRECT PLACE)
                try:
                    result = collection.insert_one({
                        "name": name,
                        "age": age,
                        "gender": gender,
                        "income": income,
                        "utility_bill": utility_bill,
                        "repayment_history": repayment_history,
                        "score": score,
                        "risk_level": risk_level,
                        "timestamp": time.time()
                    })

                    st.success(f"✅ Data saved! ID: {result.inserted_id}")

                except Exception as e:
                    st.error(f"❌ Error saving data: {e}")
                                    
                # LOGICAL ERROR 4: Data is not saved anywhere yet

    elif choice == "Dashboard":
        st.subheader("Lender Rules Engine Overview")
         # Load data from MongoDB
        try:
            data = list(collection.find())
            if data:
                df = pd.DataFrame(data)
                st.dataframe(df)
            else:
                st.info("No data available yet.")
        except:
            st.warning("Database connection issue.")
        # Placeholder for visual charts
        chart_data = pd.DataFrame(np.random.randn(20, 3), columns=['Approved', 'Rejected', 'Pending'])
        st.line_chart(chart_data)

if __name__ == '__main__':
    main()
