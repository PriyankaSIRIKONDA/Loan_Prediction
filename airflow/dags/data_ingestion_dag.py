import logging
from datetime import datetime, timedelta
import pandas as pd
import os
import json
from airflow.decorators import dag, task
from airflow.utils.dates import days_ago
from airflow.exceptions import AirflowSkipException
import sys
import random

# Add parent directory to python path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# Import database models
from database.database import SessionLocal, DataQualityIssue

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration with relative paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
RAW_DATA_PATH = os.path.join(BASE_DIR, "raw_data")
GOOD_DATA_PATH = os.path.join(BASE_DIR, "good_data")
BAD_DATA_PATH = os.path.join(BASE_DIR, "bad_data")
REPORTS_PATH = os.path.join(BASE_DIR, "reports")
PROCESSED_FILES_PATH = os.path.join(BASE_DIR, "processed_files.json")

# Create directories if they don't exist
for path in [RAW_DATA_PATH, GOOD_DATA_PATH, BAD_DATA_PATH, REPORTS_PATH]:
    os.makedirs(path, exist_ok=True)
    logger.info(f"Directory ready: {path}")

# Database session
def get_db_session():
    db = SessionLocal()
    try:
        return db
    finally:
        db.close()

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
            
            # First check for string values in numeric fields before conversion
            numeric_fields = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
            string_in_numeric_fields = pd.Series(False, index=df.index)
            
            # Check each numeric field for non-numeric values
            for field in numeric_fields:
                if field in df.columns:
                    # Check which values can't be converted to float
                    is_numeric = pd.to_numeric(df[field], errors='coerce').notna()
                    if not is_numeric.all():
                        string_in_numeric_fields |= ~is_numeric
                        logger.warning(f"Found non-numeric values in {field}: {df.loc[~is_numeric, field].unique()}")
            
            # Convert numeric columns and handle missing values
            try:
                # Convert to numeric but don't mark as NaN
                df['ApplicantIncome'] = pd.to_numeric(df['ApplicantIncome'], errors='coerce')
                df['LoanAmount'] = pd.to_numeric(df['LoanAmount'], errors='coerce')
                df['Credit_History'] = pd.to_numeric(df['Credit_History'], errors='coerce')
                
                # Fill missing values with reasonable defaults
                df['ApplicantIncome'] = df['ApplicantIncome'].fillna(0)
                df['LoanAmount'] = df['LoanAmount'].fillna(0)
                df['Gender'] = df['Gender'].fillna('Male')  # Most common value
                df['Married'] = df['Married'].fillna('Y')  # Most common value
                df['Education'] = df['Education'].fillna('Graduate')  # Most common value
                df['Property_Area'] = df['Property_Area'].fillna('Urban')  # Most common value
            except Exception as e:
                logger.warning(f"Error preprocessing columns: {str(e)}")
            
            # Less strict validation rules - focus on critical fields
            validation_rules = {
                'Loan_ID': lambda x: x.notna(),  # Loan ID must exist
                'ApplicantIncome': lambda x: (x >= 0) & x.notna(),  # Income should be non-negative and not null
                'LoanAmount': lambda x: (x >= 0) & x.notna(),  # Loan amount should be non-negative and not null
                # Allow common values and handle nulls more gracefully
                'Gender': lambda x: x.isin(['Male', 'Female', 'M', 'F']) | x.isna(),
                'Married': lambda x: x.isin(['Y', 'N', 'Yes', 'No']) | x.isna(),
                'Education': lambda x: x.isin(['Graduate', 'Not Graduate']) | x.isna(),
                'Property_Area': lambda x: x.isin(['Urban', 'Semiurban', 'Rural']) | x.isna()
            }
            
            # Flag for critical errors that should fail the row
            critical_errors = ['Loan_ID']
            numeric_fields = ['ApplicantIncome', 'LoanAmount', 'Credit_History']
            
            # Create initial mask - all rows are valid by default
            valid_rows_mask = pd.Series(True, index=df.index)
            
            # Mark rows with string values in numeric fields as invalid
            valid_rows_mask &= ~string_in_numeric_fields
            
            validation_results = {}
            validation_results['string_in_numeric'] = {
                'invalid_count': sum(string_in_numeric_fields),
                'valid_rate': float((~string_in_numeric_fields).mean()),
                'error': 'String values found in numeric fields'
            }
            
            for column, rule in validation_rules.items():
                if column not in df.columns:
                    logger.error(f"Required column missing: {column}")
                    validation_results[column] = {
                        'invalid_count': len(df),
                        'valid_rate': 0.0,
                        'error': 'Column missing'
                    }
                    # Only mark all rows invalid if it's a critical column
                    if column in critical_errors:
                        valid_rows_mask &= False
                else:
                    column_mask = rule(df[column])
                    # Only update valid_rows_mask for critical columns or numeric fields
                    if column in critical_errors or column in numeric_fields:
                        valid_rows_mask &= column_mask
                    
                    validation_results[column] = {
                        'invalid_count': (~column_mask).sum(),
                        'valid_rate': float(column_mask.mean()),
                        'error': None if column_mask.all() else 'Invalid values'
                    }
            
            # Count the rows
            total_rows = len(df)
            valid_rows = sum(valid_rows_mask)
            invalid_rows = total_rows - valid_rows
            error_rate = invalid_rows / total_rows if total_rows > 0 else 1.0
            
            # Log the validation results
            logger.info(f"Validation complete: {valid_rows} valid, {invalid_rows} invalid rows")
            for col, result in validation_results.items():
                if result['invalid_count'] > 0:
                    logger.info(f"Column '{col}': {result['invalid_count']} invalid values")
            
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
            
            # Create database record
            session = get_db_session()
            try:
                # Convert error_rate to string to avoid JSON serialization issues
                error_rate_str = str(stats['error_rate'])
                
                # Format validation results to avoid serialization issues
                validation_results = {}
                for column, result in validation_info['validation_results'].items():
                    validation_results[column] = {
                        'invalid_count': result['invalid_count'],
                        'valid_rate': float(result['valid_rate']),
                        'error': str(result['error']) if result['error'] else None
                    }
                
                # Create data quality issue record using imported model
                data_quality_issue = DataQualityIssue(
                    file_name=validation_info['file_name'],
                    total_rows=stats['total_rows'],
                    valid_rows=stats['valid_rows'],
                    invalid_rows=stats['invalid_rows'],
                    error_rate=error_rate_str,
                    criticality=stats['criticality'],
                    error_details=validation_results
                )
                
                session.add(data_quality_issue)
                session.commit()
                logger.info(f"Successfully saved statistics for {validation_info['file_name']}")
                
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
                logger.error(f"Database error in save_statistics: {str(e)}")
                raise
            finally:
                session.close()
            
            return validation_info
        except Exception as e:
            logger.error(f"Error in save_statistics: {str(e)}")
            # Return validation_info even on error to allow other tasks to continue
            return validation_info

    @task
    def split_and_save_data(validation_info: dict):
        """Split and save data based on validation results"""
        try:
            df = pd.DataFrame.from_dict(validation_info['data'])
            valid_rows_mask = validation_info['valid_rows_mask']
            file_name = validation_info['file_name']
            
            # Get good and bad data
            try:
                # Convert mask to boolean array if it's a list
                if isinstance(valid_rows_mask, list):
                    valid_rows_mask = pd.Series(valid_rows_mask, index=df.index).astype(bool)
                
                good_data = df[valid_rows_mask]
                bad_data = df[~valid_rows_mask]
                
                logger.info(f"Split complete: {len(good_data)} good rows, {len(bad_data)} bad rows")
            except Exception as e:
                logger.error(f"Error splitting data: {str(e)}")
                # In case of error, treat all data as bad
                good_data = pd.DataFrame(columns=df.columns)
                bad_data = df
            
            base_name = os.path.splitext(file_name)[0]
            
            # Save good data if we have any
            if len(good_data) > 0:
                try:
                    good_file_path = os.path.join(GOOD_DATA_PATH, f"{base_name}_good.csv")
                    good_data.to_csv(good_file_path, index=False)
                    logger.info(f"Saved {len(good_data)} valid rows to {good_file_path}")
                except Exception as e:
                    logger.error(f"Error saving good data: {str(e)}")
            else:
                logger.warning(f"No good data to save for {file_name}")
            
            # Save bad data if we have any
            if len(bad_data) > 0:
                try:
                    bad_file_path = os.path.join(BAD_DATA_PATH, f"{base_name}_bad.csv")
                    bad_data.to_csv(bad_file_path, index=False)
                    logger.info(f"Saved {len(bad_data)} invalid rows to {bad_file_path}")
                except Exception as e:
                    logger.error(f"Error saving bad data: {str(e)}")
            else:
                logger.warning(f"No bad data to save for {file_name}")
            
            # Log completion
            logger.info(f"Completed processing file: {validation_info['file_path']}")
            
            return validation_info
        except Exception as e:
            logger.error(f"Error in split_and_save_data: {str(e)}")
            # Return validation_info even on error
            return validation_info

    @task
    def send_alerts(validation_info: dict):
        """Generate report and alert"""
        try:
            if validation_info['statistics']['invalid_rows'] > 0:
                # Create a report with simpler structure
                report_data = {
                    'file_name': validation_info['file_name'],
                    'statistics': {
                        'total_rows': validation_info['statistics']['total_rows'],
                        'valid_rows': validation_info['statistics']['valid_rows'],
                        'invalid_rows': validation_info['statistics']['invalid_rows'],
                        'error_rate': float(validation_info['statistics']['error_rate']),
                        'criticality': validation_info['statistics']['criticality']
                    },
                    'validation_results': {},
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }
                
                # Process validation results to ensure JSON serializable
                for column, result in validation_info['validation_results'].items():
                    report_data['validation_results'][column] = {
                        'invalid_count': int(result['invalid_count']),
                        'valid_rate': float(result['valid_rate']),
                        'error': str(result['error']) if result['error'] else None
                    }
                
                # Save report to file
                report_file_name = f"{os.path.splitext(validation_info['file_name'])[0]}_report.json"
                report_path = os.path.join(REPORTS_PATH, report_file_name)
                
                try:
                    with open(report_path, 'w') as f:
                        json.dump(report_data, f, indent=2, default=str)
                    logger.info(f"Report saved to {report_path}")
                except Exception as e:
                    logger.error(f"Error saving report to {report_path}: {str(e)}")
                
                # In a real scenario, we'd send alert via Teams or other channels
                # For now, we'll just log the alert
                criticality = validation_info['statistics']['criticality']
                error_rate = validation_info['statistics']['error_rate']
                logger.warning(f"ALERT: {criticality} data quality issues detected in {validation_info['file_name']}")
                logger.warning(f"Error rate: {error_rate:.2%}, Report: {report_path}")
                
            return validation_info
        except Exception as e:
            logger.error(f"Error in send_alerts: {str(e)}")
            # Return validation_info even on error to allow other tasks to continue
            return validation_info

    # Define the task dependencies
    file_info = read_data()
    validation_info = validate_data(file_info)
    stats_info = save_statistics(validation_info)
    send_alerts(stats_info)
    split_and_save_data(stats_info)

loan_data_ingestion_dag = loan_data_ingestion() 