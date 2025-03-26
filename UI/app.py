import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import json
import io

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Loan Prediction App",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page", 
    ["Make Prediction", "Past Predictions"]
)

def make_prediction(data, source="webapp"):
    """Make API call to prediction endpoint"""
    url = f"{API_URL}/predict"
    payload = {
        "data": data,
        "source": source
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error making prediction: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            st.error(f"Response: {e.response.text}")
        return None

def get_past_predictions(source=None, start_date=None, end_date=None):
    """Get past predictions from API"""
    url = f"{API_URL}/past-predictions"
    params = {}
    
    if source and source.lower() != "all":
        params["source"] = source
    if start_date:
        params["start_date"] = start_date.strftime("%Y-%m-%d")
    if end_date:
        params["end_date"] = end_date.strftime("%Y-%m-%d")
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching past predictions: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            st.error(f"Response: {e.response.text}")
        return []


if page == "Make Prediction":
    st.title("Loan Approval Prediction")
    
    # Create tabs for single and batch prediction
    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])
    
    with tab1:
        st.header("Enter Loan Application Details")
        
        # Create form for user input
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                gender = st.selectbox("Gender", ["Male", "Female"])
                married = st.selectbox("Married", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
                education = st.selectbox("Education", ["Graduate", "Not Graduate"])
                self_employed = st.selectbox("Self Employed", ["Yes", "No"])
            
            with col2:
                applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)
                coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0)
                loan_amount = st.number_input("Loan Amount (thousands)", min_value=0, value=100)
                loan_amount_term = st.number_input("Loan Term (months)", min_value=12, value=360)
                credit_history = st.selectbox("Credit History (0=Poor, 1=Good)", [0, 1])
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
            
            submitted = st.form_submit_button("Predict Loan Approval")
        
        if submitted:
            # Prepare data for API
            loan_application = {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": float(applicant_income),
                "CoapplicantIncome": float(coapplicant_income),
                "LoanAmount": float(loan_amount),
                "Loan_Amount_Term": float(loan_amount_term),
                "Credit_History": float(credit_history),
                "Property_Area": property_area
            }
            
            predictions = make_prediction([loan_application])
            
            if predictions:
                prediction = predictions[0]
                
                st.subheader("Prediction Result")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    result = "APPROVED ✅" if prediction["prediction"] == "Y" else "DENIED ❌"
                    st.markdown(f"### Loan: {result}")
                    st.markdown(f"**Probability:** {prediction['probability']:.2%}")
                    st.markdown(f"**Loan ID:** {prediction['loan_id']}")
                    st.markdown(f"**Timestamp:** {prediction['timestamp']}")
                
                with col2:
                    
                    import plotly.graph_objects as go
                    
                    labels = ['Approved', 'Denied']
                    values = [prediction['probability'], 1 - prediction['probability']]
                    colors = ['green', 'red']
                    
                    fig = go.Figure(data=[go.Pie(
                        labels=labels,
                        values=values,
                        hole=.3,
                        marker_colors=colors
                    )])
                    
                    fig.update_layout(title_text="Loan Approval Probability")
                    st.plotly_chart(fig)
                
                
                st.subheader("Features Used")
                features_df = pd.DataFrame([loan_application])
                st.dataframe(features_df)
    
    with tab2:
        st.header("Upload CSV for Batch Prediction")
        
        
        sample_data = pd.DataFrame({
            'Gender': ['Male', 'Female'],
            'Married': ['Yes', 'No'],
            'Dependents': ['0', '2'],
            'Education': ['Graduate', 'Not Graduate'],
            'Self_Employed': ['No', 'Yes'],
            'ApplicantIncome': [5000, 3500],
            'CoapplicantIncome': [1500, 0],
            'LoanAmount': [128, 66],
            'Loan_Amount_Term': [360, 180],
            'Credit_History': [1, 0],
            'Property_Area': ['Urban', 'Rural']
        })
        
        # Convert sample data to CSV for download
        csv = sample_data.to_csv(index=False)
        st.download_button(
            label="Download Sample CSV",
            data=csv,
            file_name="loan_application_template.csv",
            mime="text/csv"
        )
        
        uploaded_file = st.file_uploader("Upload CSV file", type="csv")
        
        if uploaded_file is not None:
        
            try:
                df = pd.read_csv(uploaded_file)
                st.subheader("Preview of uploaded data")
                st.dataframe(df.head())
                
                
                required_columns = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                                   'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
                                   'Loan_Amount_Term', 'Property_Area']
                
                missing_columns = [col for col in required_columns if col not in df.columns]
                
                if missing_columns:
                    st.error(f"Missing required columns: {', '.join(missing_columns)}")
                else:
                    
                    if st.button("Make Predictions"):
                        
                        loan_applications = df.to_dict(orient="records")
                        
                        
                        predictions = make_prediction(loan_applications)
                        
                        if predictions:
                            
                            result_df = pd.DataFrame(loan_applications)
                            
                        
                            pred_df = pd.DataFrame([
                                {
                                    "loan_id": p["loan_id"],
                                    "prediction": p["prediction"],
                                    "probability": p["probability"],
                                    "result": "APPROVED" if p["prediction"] == "Y" else "DENIED"
                                }
                                for p in predictions
                            ])
                            
                            
                            final_df = pd.concat([result_df, pred_df], axis=1)
                            
                            
                            st.subheader("Prediction Results")
                            st.dataframe(final_df)
                            
                            
                            csv = final_df.to_csv(index=False)
                            st.download_button(
                                label="Download Results",
                                data=csv,
                                file_name="loan_predictions.csv",
                                mime="text/csv"
                            )
                            
                            
                            st.subheader("Summary")
                            total = len(predictions)
                            approved = sum(1 for p in predictions if p["prediction"] == "Y")
                            denied = total - approved
                            
                            col1, col2, col3 = st.columns(3)
                            col1.metric("Total Applications", total)
                            col2.metric("Approved", approved)
                            col3.metric("Denied", denied)
                            
                            
                            import plotly.graph_objects as go
                            
                            fig = go.Figure(data=[go.Pie(
                                labels=['Approved', 'Denied'],
                                values=[approved, denied],
                                hole=.3,
                                marker_colors=['green', 'red']
                            )])
                            
                            fig.update_layout(title_text="Approval Distribution")
                            st.plotly_chart(fig)
            
            except Exception as e:
                st.error(f"Error processing CSV file: {str(e)}")

# Past Predictions Page
elif page == "Past Predictions":
    st.title("Past Predictions")
    
    st.subheader("Filter Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        source = st.selectbox(
            "Prediction Source",
            ["all", "webapp", "scheduled"],
            index=0
        )
    
    with col2:
        start_date = st.date_input(
            "Start Date",
            datetime.now() - timedelta(days=7)
        )
    
    with col3:
        end_date = st.date_input(
            "End Date",
            datetime.now()
        )
    
    # Fetch past predictions
    if st.button("Get Predictions"):
        predictions = get_past_predictions(source, start_date, end_date)
        
        if predictions:
            
            rows = []
            for p in predictions:
                row = {
                    "ID": p["id"],
                    "Loan ID": p["loan_id"],
                    "Prediction": "APPROVED" if p["prediction"] == "Y" else "DENIED",
                    "Probability": f"{p['probability']:.2%}",
                    "Timestamp": p["timestamp"],
                    "Source": p["source"].upper(),
                    **p["features"]
                }
                rows.append(row)
            
            df = pd.DataFrame(rows)
            
    
            st.subheader(f"Found {len(predictions)} predictions")
            st.dataframe(df)
            
            
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download as CSV",
                data=csv,
                file_name=f"loan_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
            
        
            st.subheader("Visualizations")
            
            col1, col2 = st.columns(2)
            
            with col1:
                
                approved = sum(1 for p in predictions if p["prediction"] == "Y")
                denied = len(predictions) - approved
                
                import plotly.graph_objects as go
                
                fig = go.Figure(data=[go.Pie(
                    labels=['Approved', 'Denied'],
                    values=[approved, denied],
                    hole=.3,
                    marker_colors=['green', 'red']
                )])
                
                fig.update_layout(title_text="Approval Distribution")
                st.plotly_chart(fig)
            
            with col2:
                
                sources = {}
                for p in predictions:
                    src = p["source"]
                    sources[src] = sources.get(src, 0) + 1
                
                fig = go.Figure(data=[go.Bar(
                    x=list(sources.keys()),
                    y=list(sources.values()),
                    marker_color=['blue', 'orange']
                )])
                
                fig.update_layout(title_text="Source Distribution")
                st.plotly_chart(fig)
        else:
            st.info("No predictions found for the selected filters.") 