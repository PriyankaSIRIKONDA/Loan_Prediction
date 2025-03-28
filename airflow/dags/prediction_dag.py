import logging
from datetime import datetime, timedelta
import pandas as pd
import os
import json
import sys
import requests
from airflow.decorators import dag, task
from airflow.utils.dates import days_ago
from airflow.exceptions import AirflowSkipException

# Add parent directory to python path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration with relative paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
GOOD_DATA_PATH = os.path.join(BASE_DIR, "good_data")
PROCESSED_PREDICTIONS_PATH = os.path.join(BASE_DIR, "processed_predictions.json")
API_URL = "http://localhost:8000"

# Create directories
os.makedirs(GOOD_DATA_PATH, exist_ok=True)
logger.info(f"Directory ready: {GOOD_DATA_PATH}")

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
            
            # Get all good data files that match the pattern from the ingestion job
            current_files = set(f for f in os.listdir(GOOD_DATA_PATH) 
                              if f.endswith('.csv') and '_good.csv' in f)
            
            # Find new files
            new_files = list(current_files - processed_files)
            logger.info(f"Found {len(new_files)} new files to process")
            
            if not new_files:
                logger.info("No new files to process. Skipping this run.")
                raise AirflowSkipException("No new files to process")
            
            return new_files
            
        except Exception as e:
            logger.error(f"Error in check_for_new_data: {str(e)}")
            raise

    @task
    def make_predictions(file_name: str):
        """Make predictions via API call"""
        try:
            # Load data
            file_path = os.path.join(GOOD_DATA_PATH, file_name)
            if not os.path.exists(file_path):
                raise Exception(f"File not found: {file_path}")
            
            df = pd.read_csv(file_path)
            logger.info(f"Making predictions for {len(df)} records from {file_name}")
            
            # Pre-process data to catch any potential issues
            # Convert numeric fields to ensure they're valid
            numeric_fields = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
            for field in numeric_fields:
                if field in df.columns:
                    # Check which values can't be converted to float
                    non_numeric_mask = pd.to_numeric(df[field], errors='coerce').isna() & df[field].notna()
                    if non_numeric_mask.any():
                        logger.warning(f"Found {non_numeric_mask.sum()} non-numeric values in {field}")
                        # Remove or fix rows with non-numeric values
                        problem_values = df.loc[non_numeric_mask, field].unique()
                        logger.warning(f"Problem values: {problem_values}")
                        
                        # Attempt to fix by replacing with 0
                        df.loc[non_numeric_mask, field] = 0
                        logger.info(f"Replaced non-numeric values in {field} with 0")
            
            # Prepare data for API
            records = []
            for _, row in df.iterrows():
                try:
                    # Convert row to dict and handle any data type issues
                    record = row.to_dict()
                    
                    # Explicitly convert numeric fields to ensure they're valid
                    for field in numeric_fields:
                        if field in record and record[field] is not None:
                            try:
                                record[field] = float(record[field])
                            except (ValueError, TypeError):
                                record[field] = 0.0  # Default to 0 if conversion fails
                    
                    records.append(record)
                except Exception as e:
                    logger.error(f"Error processing row: {e}")
                    # Skip this row rather than failing the entire batch
            
            if not records:
                logger.warning(f"No valid records found in {file_name}")
                # Update processed files list to avoid retrying
                if os.path.exists(PROCESSED_PREDICTIONS_PATH):
                    with open(PROCESSED_PREDICTIONS_PATH, 'r') as f:
                        processed_files = set(json.load(f))
                else:
                    processed_files = set()
                
                processed_files.add(file_name)
                
                with open(PROCESSED_PREDICTIONS_PATH, 'w') as f:
                    json.dump(list(processed_files), f)
                
                return {
                    "file_name": file_name,
                    "records_processed": 0,
                    "predictions_received": 0,
                    "status": "No valid records"
                }
            
            # Call the prediction API
            api_data = {
                "data": records,
                "source": "scheduled"  # Mark as scheduled prediction
            }
            
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json=api_data,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code != 200:
                    logger.error(f"API call failed with status {response.status_code}: {response.text}")
                    # Still mark the file as processed to avoid infinite retries
                    if os.path.exists(PROCESSED_PREDICTIONS_PATH):
                        with open(PROCESSED_PREDICTIONS_PATH, 'r') as f:
                            processed_files = set(json.load(f))
                    else:
                        processed_files = set()
                    
                    processed_files.add(file_name)
                    
                    with open(PROCESSED_PREDICTIONS_PATH, 'w') as f:
                        json.dump(list(processed_files), f)
                    
                    return {
                        "file_name": file_name,
                        "records_processed": len(records),
                        "predictions_received": 0,
                        "status": f"API error: {response.status_code}"
                    }
                
                predictions = response.json()
                logger.info(f"Received {len(predictions)} predictions from API")
            except Exception as e:
                logger.error(f"Exception during API call: {str(e)}")
                return {
                    "file_name": file_name,
                    "records_processed": len(records),
                    "predictions_received": 0,
                    "status": f"API call exception: {str(e)}"
                }
            
            # Update processed files list
            if os.path.exists(PROCESSED_PREDICTIONS_PATH):
                with open(PROCESSED_PREDICTIONS_PATH, 'r') as f:
                    processed_files = set(json.load(f))
            else:
                processed_files = set()
            
            processed_files.add(file_name)
            
            with open(PROCESSED_PREDICTIONS_PATH, 'w') as f:
                json.dump(list(processed_files), f)
            
            logger.info(f"Successfully processed {file_name}")
            
            # Return info about the predictions
            return {
                "file_name": file_name,
                "records_processed": len(records),
                "predictions_received": len(predictions),
                "status": "Success"
            }
            
        except Exception as e:
            logger.error(f"Error processing {file_name}: {str(e)}")
            # Don't raise the exception - just return the error info
            return {
                "file_name": file_name,
                "error": str(e),
                "status": "Failed"
            }

    # Define task dependencies
    new_files = check_for_new_data()
    make_predictions.expand(file_name=new_files)

loan_prediction_dag = loan_prediction() 