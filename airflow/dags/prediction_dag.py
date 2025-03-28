import logging
from datetime import datetime, timedelta
import pandas as pd
import os
import json
from airflow.decorators import dag, task
from airflow.utils.dates import days_ago
from airflow.exceptions import AirflowSkipException
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import joblib
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
BASE_PATH = "/Users/nasibamammadli/Downloads/loan_data"
GOOD_DATA_PATH = os.path.join(BASE_PATH, "good_data")
MODEL_PATH = os.path.join(BASE_PATH, "models")
PROCESSED_PREDICTIONS_PATH = os.path.join(BASE_PATH, "processed_predictions.json")

# Create directories
for path in [GOOD_DATA_PATH, MODEL_PATH]:
    os.makedirs(path, exist_ok=True)
    logger.info(f"Directory ready: {path}")

# Database setup
DB_URL = "postgresql://airflow:airflow@localhost:5432/airflow_db"
engine = create_engine(DB_URL)
Session = sessionmaker(bind=engine)
Base = declarative_base()

class ModelMetrics(Base):
    __tablename__ = 'model_metrics'
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    filename = Column(String)
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    total_predictions = Column(Integer)
    positive_predictions = Column(Integer)

Base.metadata.create_all(engine)

@dag(
    dag_id='loan_prediction',
    description='Make predictions on new loan data',
    schedule=timedelta(minutes=2),
    start_date=days_ago(1),
    catchup=False,
    max_active_runs=1
)
def loan_prediction():
    
    @task
    def check_for_new_data():
        """Check for new files in good_data folder"""
        try:
            # Load processed files
            if os.path.exists(PROCESSED_PREDICTIONS_PATH):
                with open(PROCESSED_PREDICTIONS_PATH, 'r') as f:
                    processed_files = set(json.load(f))
            else:
                processed_files = set()
            
            # Get all good data files
            current_files = set(f for f in os.listdir(GOOD_DATA_PATH) 
                              if f.endswith('.csv'))
            
            # Find new files
            new_files = list(current_files - processed_files)
            logger.info(f"Found {len(new_files)} new files to process")
            
            if not new_files:
                raise AirflowSkipException("No new files to process")
            
            return new_files
            
        except Exception as e:
            logger.error(f"Error in check_for_new_data: {str(e)}")
            raise

    @task
    def make_predictions(file_name: str):
        """Make predictions on a file"""
        try:
            # Load model
            model_path = os.path.join(MODEL_PATH, 'decision_tree_model.pkl')
            if not os.path.exists(model_path):
                raise Exception(f"Model not found: {model_path}")
            
            model = joblib.load(model_path)
            
            # Load data
            file_path = os.path.join(GOOD_DATA_PATH, file_name)
            if not os.path.exists(file_path):
                raise Exception(f"File not found: {file_path}")
            
            df = pd.read_csv(file_path)
            
            # Prepare features
            df['Education_Graduate'] = (df['Education'] == 'Graduate').astype(int)
            X = df[['ApplicantIncome', 'LoanAmount', 'Credit_History', 'Education_Graduate']]
            y = (df['Loan_Status'] == 'Y').astype(int)
            
            # Make predictions
            predictions = model.predict(X)
            
            # Calculate metrics
            metrics = {
                'accuracy': float(accuracy_score(y, predictions)),
                'precision': float(precision_score(y, predictions, zero_division=0)),
                'recall': float(recall_score(y, predictions, zero_division=0)),
                'f1': float(f1_score(y, predictions, zero_division=0)),
                'total_predictions': len(predictions),
                'positive_predictions': sum(predictions)
            }
            
            # Save metrics to database
            session = Session()
            try:
                metrics_record = ModelMetrics(
                    filename=file_name,
                    accuracy=metrics['accuracy'],
                    precision=metrics['precision'],
                    recall=metrics['recall'],
                    f1_score=metrics['f1'],
                    total_predictions=metrics['total_predictions'],
                    positive_predictions=metrics['positive_predictions']
                )
                session.add(metrics_record)
                session.commit()
                
                # Update processed files list
                if os.path.exists(PROCESSED_PREDICTIONS_PATH):
                    with open(PROCESSED_PREDICTIONS_PATH, 'r') as f:
                        processed_files = set(json.load(f))
                else:
                    processed_files = set()
                
                processed_files.add(file_name)
                
                with open(PROCESSED_PREDICTIONS_PATH, 'w') as f:
                    json.dump(list(processed_files), f)
                
                logger.info(f"Processed {file_name} - Accuracy: {metrics['accuracy']:.2f}")
                
                # Save improved model if accuracy is good
                if metrics['accuracy'] > 0.8:
                    new_model_path = os.path.join(
                        MODEL_PATH, 
                        f'decision_tree_model_{datetime.now().strftime("%Y%m%d_%H%M")}.pkl'
                    )
                    joblib.dump(model, new_model_path)
                    logger.info(f"Saved improved model to: {new_model_path}")
                
                return True
                
            except Exception as e:
                session.rollback()
                raise
            finally:
                session.close()
                
        except Exception as e:
            logger.error(f"Error processing {file_name}: {str(e)}")
            raise

    # Define task dependencies
    new_files = check_for_new_data()
    make_predictions.expand(file_name=new_files)

loan_prediction_dag = loan_prediction() 