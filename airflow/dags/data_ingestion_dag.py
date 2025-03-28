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
import random

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
BASE_PATH = "/Users/nasibamammadli/Downloads/loan_data"
RAW_DATA_PATH = os.path.join(BASE_PATH, "split_data")
GOOD_DATA_PATH = os.path.join(BASE_PATH, "good_data")
BAD_DATA_PATH = os.path.join(BASE_PATH, "bad_data")
REPORTS_PATH = os.path.join(BASE_PATH, "reports")
PROCESSED_FILES_PATH = os.path.join(BASE_PATH, "processed_files.json")

# Create directories if they don't exist
for path in [RAW_DATA_PATH, GOOD_DATA_PATH, BAD_DATA_PATH, REPORTS_PATH]:
    os.makedirs(path, exist_ok=True)
    logger.info(f"Directory ready: {path}")

# Database setup
DB_URL = "postgresql://airflow:airflow@localhost:5432/airflow_db"
engine = create_engine(DB_URL)
Session = sessionmaker(bind=engine)
Base = declarative_base()

class DataStats(Base):
    __tablename__ = 'data_statistics'
    id = Column(Integer, primary_key=True)
    filename = Column(String)
    total_rows = Column(Integer)
    valid_rows = Column(Integer)
    invalid_rows = Column(Integer)
    error_rate = Column(Float)
    criticality = Column(String)
    timestamp = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(engine)

@dag(
    dag_id='loan_data_ingestion',
    description='Ingest and validate loan data files',
    schedule=timedelta(minutes=1),
    start_date=days_ago(1),
    catchup=False,
    max_active_runs=1
)
def loan_data_ingestion():
    
    @task
    def read_data():
        """Read one random file from raw data folder"""
        try:
            # Load processed files
            if os.path.exists(PROCESSED_FILES_PATH):
                with open(PROCESSED_FILES_PATH, 'r') as f:
                    processed_files = set(json.load(f))
            else:
                processed_files = set()
            
            # Get unprocessed files
            all_files = set(f for f in os.listdir(RAW_DATA_PATH) if f.endswith('.csv'))
            unprocessed_files = list(all_files - processed_files)
            
            if not unprocessed_files:
                raise AirflowSkipException("No new files to process")
            
            selected_file = random.choice(unprocessed_files)
            file_path = os.path.join(RAW_DATA_PATH, selected_file)
            
            try:
                df = pd.read_csv(file_path)
                logger.info(f"Processing file: {file_path}")
                
                return {
                    'file_path': file_path,
                    'file_name': selected_file,
                    'data': df.to_dict()
                }
            except Exception as e:
                logger.error(f"Error reading file {file_path}: {str(e)}")
                # Add to processed files to avoid retrying corrupted files
                processed_files.add(selected_file)
                with open(PROCESSED_FILES_PATH, 'w') as f:
                    json.dump(list(processed_files), f)
                raise
                
        except AirflowSkipException:
            raise
        except Exception as e:
            logger.error(f"Error in read_data: {str(e)}")
            raise

    @task
    def validate_data(file_info: dict) -> dict:
        """Validate data quality"""
        try:
            df = pd.DataFrame.from_dict(file_info['data'])
            
            # Convert numeric columns
            try:
                df['ApplicantIncome'] = pd.to_numeric(df['ApplicantIncome'], errors='coerce')
                df['LoanAmount'] = pd.to_numeric(df['LoanAmount'], errors='coerce')
            except Exception as e:
                logger.warning(f"Error converting numeric columns: {str(e)}")
            
            validation_rules = {
                'Loan_ID': lambda x: x.notna(),
                'ApplicantIncome': lambda x: (x > 0) & (x.notna()),
                'LoanAmount': lambda x: (x > 0) & (x.notna()),
                'Gender': lambda x: x.isin(['Male', 'Female']),
                'Married': lambda x: x.isin(['Y', 'N']),
                'Education': lambda x: x.isin(['Graduate', 'Not Graduate']),
                'Property_Area': lambda x: x.isin(['Urban', 'Semiurban', 'Rural'])
            }
            
            valid_rows_mask = pd.Series(True, index=df.index)
            validation_results = {}
            
            for column, rule in validation_rules.items():
                if column not in df.columns:
                    logger.error(f"Required column missing: {column}")
                    validation_results[column] = {
                        'invalid_count': len(df),
                        'valid_rate': 0.0,
                        'error': 'Column missing'
                    }
                    valid_rows_mask &= False
                else:
                    column_mask = rule(df[column])
                    valid_rows_mask &= column_mask
                    validation_results[column] = {
                        'invalid_count': (~column_mask).sum(),
                        'valid_rate': float(column_mask.mean()),
                        'error': None if column_mask.all() else 'Invalid values'
                    }
            
            total_rows = len(df)
            valid_rows = sum(valid_rows_mask)
            invalid_rows = total_rows - valid_rows
            error_rate = invalid_rows / total_rows if total_rows > 0 else 1.0
            
            return {
                **file_info,
                'validation_results': validation_results,
                'valid_rows_mask': valid_rows_mask.tolist(),
                'statistics': {
                    'total_rows': total_rows,
                    'valid_rows': valid_rows,
                    'invalid_rows': invalid_rows,
                    'error_rate': error_rate,
                    'criticality': "HIGH" if error_rate > 0.5 else "MEDIUM" if error_rate > 0.2 else "LOW"
                }
            }
        except Exception as e:
            logger.error(f"Error in validate_data: {str(e)}")
            raise

    @task
    def save_statistics(validation_info: dict):
        """Save statistics to database"""
        try:
            stats = validation_info['statistics']
            stats_record = DataStats(
                filename=validation_info['file_name'],
                total_rows=stats['total_rows'],
                valid_rows=stats['valid_rows'],
                invalid_rows=stats['invalid_rows'],
                error_rate=stats['error_rate'],
                criticality=stats['criticality']
            )
            
            session = Session()
            try:
                session.add(stats_record)
                session.commit()
                
                # Update processed files list
                if os.path.exists(PROCESSED_FILES_PATH):
                    with open(PROCESSED_FILES_PATH, 'r') as f:
                        processed_files = set(json.load(f))
                else:
                    processed_files = set()
                
                processed_files.add(validation_info['file_name'])
                
                with open(PROCESSED_FILES_PATH, 'w') as f:
                    json.dump(list(processed_files), f)
                
            except Exception as e:
                session.rollback()
                raise
            finally:
                session.close()
            
            return validation_info
        except Exception as e:
            logger.error(f"Error in save_statistics: {str(e)}")
            raise

    @task
    def split_and_save_data(validation_info: dict):
        """Split and save data"""
        try:
            df = pd.DataFrame.from_dict(validation_info['data'])
            valid_rows_mask = validation_info['valid_rows_mask']
            file_name = validation_info['file_name']
            
            good_data = df[valid_rows_mask]
            bad_data = df[~pd.Series(valid_rows_mask)]
            
            base_name = os.path.splitext(file_name)[0]
            
            if len(good_data) > 0:
                good_file_path = os.path.join(GOOD_DATA_PATH, f"{base_name}_good.csv")
                good_data.to_csv(good_file_path, index=False)
                logger.info(f"Saved {len(good_data)} valid rows to {good_file_path}")
            
            if len(bad_data) > 0:
                bad_file_path = os.path.join(BAD_DATA_PATH, f"{base_name}_bad.csv")
                bad_data.to_csv(bad_file_path, index=False)
                logger.info(f"Saved {len(bad_data)} invalid rows to {bad_file_path}")
            
            # Remove original file
            if os.path.exists(validation_info['file_path']):
                os.remove(validation_info['file_path'])
                logger.info(f"Removed original file: {validation_info['file_path']}")
            
        except Exception as e:
            logger.error(f"Error in split_and_save_data: {str(e)}")
            raise

    @task
    def send_alerts(validation_info: dict):
        """Generate report and alert"""
        try:
            if validation_info['statistics']['invalid_rows'] > 0:
                report = {
                    'file_name': validation_info['file_name'],
                    'statistics': validation_info['statistics'],
                    'validation_results': validation_info['validation_results'],
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                
                report_path = os.path.join(REPORTS_PATH, 
                    f"{validation_info['file_name']}_report.json")
                with open(report_path, 'w') as f:
                    json.dump(report, f, indent=4)
                
                logger.info(
                    f"Data Quality Alert - {validation_info['statistics']['criticality']} "
                    f"Criticality for file {validation_info['file_name']}"
                )
        except Exception as e:
            logger.error(f"Error in send_alerts: {str(e)}")
            raise

    # Define task dependencies
    file_info = read_data()
    validated_info = validate_data(file_info)
    stats_saved = save_statistics(validated_info)
    # Run these tasks in parallel
    split_and_save_data(stats_saved)
    send_alerts(stats_saved)

loan_data_ingestion_dag = loan_data_ingestion() 