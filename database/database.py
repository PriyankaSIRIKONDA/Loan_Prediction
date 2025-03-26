from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean, JSON, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import datetime
import os

# Database URL
DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/loan_prediction"

# Create engine
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Models
class Prediction(Base):
    """Model for storing predictions and the features used"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    loan_id = Column(String, index=True)
    prediction = Column(String)
    probability = Column(Float)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    source = Column(String)  # 'webapp' or 'scheduled'
    
    # Store features used for prediction
    gender = Column(String)
    married = Column(String)
    dependents = Column(String)
    education = Column(String)
    self_employed = Column(String)
    applicant_income = Column(Float)
    coapplicant_income = Column(Float)
    loan_amount = Column(Float)
    loan_amount_term = Column(Float)
    credit_history = Column(Float)
    property_area = Column(String)
    
    def __repr__(self):
        return f"<Prediction(id={self.id}, loan_id={self.loan_id}, prediction={self.prediction})>"

class DataQualityIssue(Base):
    """Model for storing data quality issues"""
    __tablename__ = "data_quality_issues"
    
    id = Column(Integer, primary_key=True, index=True)
    file_name = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    total_rows = Column(Integer)
    valid_rows = Column(Integer)
    invalid_rows = Column(Integer)
    error_rate = Column(String)
    criticality = Column(String)
    error_details = Column(JSON)  # Store details of specific errors
    
    def __repr__(self):
        return f"<DataQualityIssue(id={self.id}, file_name={self.file_name}, criticality={self.criticality})>"

# Function to get a database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Function to initialize the database
def init_db():
    # Create tables
    Base.metadata.create_all(bind=engine)
    
if __name__ == "__main__":
    # Create tables if executed directly
    init_db()
    print("Database tables created.") 