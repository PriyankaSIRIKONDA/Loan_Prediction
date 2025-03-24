from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
import os
import sys
import logging
from pydantic import BaseModel, Field, field_validator

# Add parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import database models
from database.database import SessionLocal, Prediction, DataQualityIssue, get_db

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

# Load model and encoders
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_FILE = os.path.join(MODEL_PATH, "loan_model.joblib")
ENCODERS_FILE = os.path.join(MODEL_PATH, "encoders.joblib")

# Create app
app = FastAPI(
    title="Loan Prediction API",
    description="API for loan prediction model",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class LoanApplication(BaseModel):
    Gender: str
    Married: str
    Dependents: Any  # Allow any type initially
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: Optional[float] = None
    Property_Area: str
    Loan_ID: Optional[str] = None
    
    class Config:
        # V2 compatible settings
        from_attributes = True
        extra = "ignore"
    
    # Validators to ensure correct types
    @field_validator('Dependents')
    def convert_dependents_to_string(cls, v):
        if v is None:
            return "0"
        return str(v)
    
    @field_validator('ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History')
    def convert_to_float(cls, v, info):
        if v is None and info.field_name == 'Credit_History':
            return None
        try:
            return float(v)
        except (ValueError, TypeError):
            raise ValueError(f"Could not convert {info.field_name} value '{v}' to float")
    
    @field_validator('Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area')
    def ensure_string(cls, v, info):
        if v is None:
            raise ValueError(f"{info.field_name} cannot be None")
        return str(v)

class LoanPredictionResponse(BaseModel):
    loan_id: str
    prediction: str
    probability: float
    timestamp: datetime

class PastPredictionResponse(BaseModel):
    id: int
    loan_id: str
    prediction: str
    probability: float
    timestamp: datetime
    source: str
    features: Dict[str, Any]

class MultiPredictRequest(BaseModel):
    data: List[LoanApplication]
    source: str = "webapp"

# Load model on startup
@app.on_event("startup")
async def startup_event():
    global model, encoders
    try:
        model = joblib.load(MODEL_FILE)
        encoders = joblib.load(ENCODERS_FILE)
        logging.info("Model and encoders loaded successfully")
    except Exception as e:
        logging.error(f"Error loading model: {str(e)}")
        # Continue without model - we'll handle the error in the predict endpoint
        model = None
        encoders = None

# Helper function to preprocess the data
def preprocess_data(data: Dict[str, Any]):
    # Convert to pandas DataFrame
    df = pd.DataFrame([data])
    
    # Encode categorical features
    categorical_columns = ['Gender', 'Married', 'Dependents', 'Education', 
                           'Self_Employed', 'Property_Area']
    
    for column in categorical_columns:
        if column in encoders:
            # Get the encoder for this column
            encoder = encoders[column]
            # Transform the column
            try:
                df[column] = encoder.transform(df[column].astype(str))
            except:
                # Handle unknown values
                df[column] = -1  # Use a default value for unknown categories
    
    # Handle numerical columns
    numerical_columns = ['ApplicantIncome', 'CoapplicantIncome',
                         'LoanAmount', 'Loan_Amount_Term']
    
    for column in numerical_columns:
        df[column] = pd.to_numeric(df[column], errors='coerce')
        # Fill missing values with median (from training)
        if pd.isna(df[column]).any():
            df[column] = df[column].fillna(0)  # For simplicity, fill with 0
    
    # Return the preprocessed dataframe
    return df[['Gender', 'Married', 'Dependents', 'Education', 
              'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome',
              'LoanAmount', 'Loan_Amount_Term', 'Property_Area']]

# Endpoints
@app.get("/")
def read_root():
    return {"message": "Loan Prediction API. Use /docs for API documentation."}

@app.post("/predict", response_model=List[LoanPredictionResponse])
def predict(request: MultiPredictRequest, db: Session = Depends(get_db)):
    """
    Make predictions for one or more loan applications
    """
    if model is None or encoders is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    predictions = []
    
    for item in request.data:
        try:
            # Preprocess the data
            input_data = item.dict()
            
            # Generate a loan_id if not provided
            loan_id = input_data.get("Loan_ID")
            if not loan_id:
                loan_id = f"LOAN_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            
            # Preprocess and make prediction
            preprocessed_data = preprocess_data(input_data)
            prediction_proba = model.predict_proba(preprocessed_data)[0]
            prediction = "Y" if prediction_proba[1] > 0.5 else "N"
            probability = float(prediction_proba[1])
            
            # Save to database
            db_prediction = Prediction(
                loan_id=loan_id,
                prediction=prediction,
                probability=probability,
                source=request.source,
                gender=input_data.get("Gender"),
                married=input_data.get("Married"),
                dependents=input_data.get("Dependents"),
                education=input_data.get("Education"),
                self_employed=input_data.get("Self_Employed"),
                applicant_income=input_data.get("ApplicantIncome"),
                coapplicant_income=input_data.get("CoapplicantIncome"),
                loan_amount=input_data.get("LoanAmount"),
                loan_amount_term=input_data.get("Loan_Amount_Term"),
                credit_history=input_data.get("Credit_History"),
                property_area=input_data.get("Property_Area")
            )
            db.add(db_prediction)
            db.commit()
            db.refresh(db_prediction)
            
            # Add to response
            predictions.append(
                LoanPredictionResponse(
                    loan_id=loan_id,
                    prediction=prediction,
                    probability=probability,
                    timestamp=db_prediction.timestamp
                )
            )
        except HTTPException:
            # Re-raise HTTP exceptions
            raise
        except Exception as e:
            logging.error(f"Error making prediction: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    
    return predictions

@app.get("/past-predictions", response_model=List[PastPredictionResponse])
def get_past_predictions(
    db: Session = Depends(get_db),
    source: Optional[str] = Query(None, description="Filter by source: 'webapp', 'scheduled', or 'all'"),
    start_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD)")
):
    """
    Get past predictions with optional filtering
    """
    query = db.query(Prediction)
    
    # Apply source filter
    if source and source.lower() != "all":
        query = query.filter(Prediction.source == source)
    
    # Apply date filters
    if start_date:
        try:
            start_datetime = datetime.strptime(start_date, "%Y-%m-%d")
            query = query.filter(Prediction.timestamp >= start_datetime)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid start_date format. Use YYYY-MM-DD")
    
    if end_date:
        try:
            end_datetime = datetime.strptime(end_date, "%Y-%m-%d")
            # Include the entire end day
            end_datetime = end_datetime + timedelta(days=1)
            query = query.filter(Prediction.timestamp < end_datetime)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid end_date format. Use YYYY-MM-DD")
    
    # Execute query
    predictions = query.order_by(Prediction.timestamp.desc()).all()
    
    # Format response
    result = []
    for pred in predictions:
        # Generate a default loan_id if it's None
        loan_id = pred.loan_id or f"LOAN_DEFAULT_{pred.id}"
        
        try:
            result.append(PastPredictionResponse(
                id=pred.id,
                loan_id=loan_id,
                prediction=pred.prediction or "Unknown",
                probability=pred.probability or 0.0,
                timestamp=pred.timestamp,
                source=pred.source or "unknown",
                features={
                    "Gender": pred.gender,
                    "Married": pred.married,
                    "Dependents": pred.dependents,
                    "Education": pred.education,
                    "Self_Employed": pred.self_employed,
                    "ApplicantIncome": pred.applicant_income,
                    "CoapplicantIncome": pred.coapplicant_income,
                    "LoanAmount": pred.loan_amount,
                    "Loan_Amount_Term": pred.loan_amount_term,
                    "Credit_History": pred.credit_history,
                    "Property_Area": pred.property_area
                }
            ))
        except Exception as e:
            logging.error(f"Error formatting prediction {pred.id}: {str(e)}")
            # Continue with next prediction
    
    return result

@app.post("/save-data-quality")
def save_data_quality(data: Dict[str, Any], db: Session = Depends(get_db)):
    """
    Save data quality issues to database
    """
    try:
        issue = DataQualityIssue(
            file_name=data.get("file_name"),
            total_rows=data.get("total_rows", 0),
            valid_rows=data.get("valid_rows", 0),
            invalid_rows=data.get("invalid_rows", 0),
            error_rate=data.get("error_rate", "0%"),
            criticality=data.get("criticality", "LOW"),
            error_details=data.get("error_counts", {})
        )
        db.add(issue)
        db.commit()
        db.refresh(issue)
        return {"id": issue.id, "message": "Data quality issue saved"}
    except Exception as e:
        logging.error(f"Error saving data quality issue: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True) 