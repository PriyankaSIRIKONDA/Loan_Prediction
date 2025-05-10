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
import great_expectations as gx
import requests
from airflow.models import Variable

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

# Get Teams webhook URL from Airflow Variables
def get_teams_webhook_url():
    try:
        return Variable.get("teams_webhook_url")
    except Exception as e:
        logger.error(f"Failed to get Teams webhook URL from Airflow Variables: {str(e)}")
        return None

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
        """Validate data quality using Great Expectations"""
        try:
            df = pd.DataFrame.from_dict(file_info['data'])
            
            # Set up Great Expectations context
            context = gx.get_context()
            
            # Create a pandas Data Source
            try:
                data_source = context.data_sources.add_pandas(name="loan_data_source")
            except ValueError:
                data_source = context.datasources["loan_data_source"]
            
            # Create a Data Asset 
            data_asset = data_source.add_dataframe_asset(name="loan_dataframe_asset")
            
            # Create a Batch Definition
            batch_definition = data_asset.add_batch_definition_whole_dataframe("loan_batch_definition")
            
            # Get a batch for validation
            batch = batch_definition.get_batch(batch_parameters={"dataframe": df})
            
            # Define expectations using the batch directly
            validation_results = {}
            valid_rows_mask = pd.Series(True, index=df.index)
            
            # Loan_ID must exist
            loan_id_result = batch.validate(
                gx.expectations.ExpectColumnValuesToNotBeNull(column="Loan_ID")
            )
            # Update valid_rows_mask based on this validation
            if not loan_id_result.success and 'unexpected_index_list' in loan_id_result.result:
                for idx in loan_id_result.result['unexpected_index_list']:
                    valid_rows_mask.iloc[idx] = False
            
            # Calculate valid_rate from result details (not using success_percent)
            unexpected_count = len(loan_id_result.result.get('unexpected_index_list', []))
            total_count = loan_id_result.result.get('element_count', len(df))
            valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
            
            validation_results['Loan_ID'] = {
                'invalid_count': unexpected_count,
                'valid_rate': valid_rate,
                'error': str(loan_id_result.exception_info) if not loan_id_result.success else None
            }
            
            # ApplicantIncome should be non-negative and not null
            applicant_income_result = batch.validate(
                gx.expectations.ExpectColumnValuesToBeBetween(
                    column="ApplicantIncome", min_value=0, mostly=1.0
                )
            )
            # Update valid_rows_mask based on this validation
            if not applicant_income_result.success and 'unexpected_index_list' in applicant_income_result.result:
                for idx in applicant_income_result.result['unexpected_index_list']:
                    valid_rows_mask.iloc[idx] = False
            
            # Calculate valid_rate for ApplicantIncome
            unexpected_count = len(applicant_income_result.result.get('unexpected_index_list', []))
            total_count = applicant_income_result.result.get('element_count', len(df))
            valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
            
            validation_results['ApplicantIncome'] = {
                'invalid_count': unexpected_count,
                'valid_rate': valid_rate,
                'error': str(applicant_income_result.exception_info) if not applicant_income_result.success else None
            }
            
            # LoanAmount should be non-negative and not null
            loan_amount_result = batch.validate(
                gx.expectations.ExpectColumnValuesToBeBetween(
                    column="LoanAmount", min_value=0, mostly=1.0
                )
            )
            # Update valid_rows_mask based on this validation
            if not loan_amount_result.success and 'unexpected_index_list' in loan_amount_result.result:
                for idx in loan_amount_result.result['unexpected_index_list']:
                    valid_rows_mask.iloc[idx] = False
            
            # Calculate valid_rate for LoanAmount
            unexpected_count = len(loan_amount_result.result.get('unexpected_index_list', []))
            total_count = loan_amount_result.result.get('element_count', len(df))
            valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
            
            validation_results['LoanAmount'] = {
                'invalid_count': unexpected_count,
                'valid_rate': valid_rate,
                'error': str(loan_amount_result.exception_info) if not loan_amount_result.success else None
            }
            
            # Gender validation
            gender_result = batch.validate(
                gx.expectations.ExpectColumnValuesToBeInSet(
                    column="Gender", value_set=["Male", "Female", "M", "F"], mostly=1.0
                )
            )
            # Print validation details for debugging
            logger.info(f"Gender validation result: {gender_result.success}")
            logger.info(f"Gender unexpected values: {gender_result.result.get('unexpected_list', [])}")
            logger.info(f"Gender unexpected count: {len(gender_result.result.get('unexpected_list', []))}")
            
            # Update valid_rows_mask based on this validation
            if not gender_result.success and 'unexpected_index_list' in gender_result.result:
                logger.info(f"Gender unexpected indices: {gender_result.result['unexpected_index_list']}")
                for idx in gender_result.result['unexpected_index_list']:
                    valid_rows_mask.iloc[idx] = False
            elif not gender_result.success:
                # If unexpected_index_list is not available, try to find the indices manually
                for idx, value in enumerate(df['Gender']):
                    if pd.isna(value) or value not in ["Male", "Female", "M", "F"]:
                        logger.info(f"Manually found invalid Gender at index {idx}: {value}")
                        valid_rows_mask.iloc[idx] = False
            
            # Additional explicit check for null Gender values
            for idx, value in enumerate(df['Gender']):
                if pd.isna(value):
                    logger.info(f"Found null Gender at index {idx}")
                    valid_rows_mask.iloc[idx] = False
            
            # Calculate valid_rate for Gender
            unexpected_count = len(gender_result.result.get('unexpected_index_list', []))
            total_count = gender_result.result.get('element_count', len(df))
            valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
            
            validation_results['Gender'] = {
                'invalid_count': unexpected_count,
                'valid_rate': valid_rate,
                'error': str(gender_result.exception_info) if not gender_result.success else None
            }
            
            # Married validation
            married_result = batch.validate(
                gx.expectations.ExpectColumnValuesToBeInSet(
                    column="Married", value_set=["Y", "N", "Yes", "No"], mostly=1.0
                )
            )
            # Update valid_rows_mask based on this validation
            if not married_result.success and 'unexpected_index_list' in married_result.result:
                for idx in married_result.result['unexpected_index_list']:
                    valid_rows_mask.iloc[idx] = False
            
            # Calculate valid_rate for Married
            unexpected_count = len(married_result.result.get('unexpected_index_list', []))
            total_count = married_result.result.get('element_count', len(df))
            valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
            
            validation_results['Married'] = {
                'invalid_count': unexpected_count,
                'valid_rate': valid_rate,
                'error': str(married_result.exception_info) if not married_result.success else None
            }
            
            # Education validation
            education_result = batch.validate(
                gx.expectations.ExpectColumnValuesToBeInSet(
                    column="Education", value_set=["Graduate", "Not Graduate"], mostly=1.0
                )
            )
            # Print validation details for debugging
            logger.info(f"Education validation result: {education_result.success}")
            logger.info(f"Education unexpected values: {education_result.result.get('unexpected_list', [])}")
            logger.info(f"Education unexpected count: {len(education_result.result.get('unexpected_list', []))}")
            logger.info(f"Education result structure: {education_result.result.keys()}")
            
            # Update valid_rows_mask based on this validation
            if not education_result.success and 'unexpected_index_list' in education_result.result:
                logger.info(f"Education unexpected indices: {education_result.result['unexpected_index_list']}")
                for idx in education_result.result['unexpected_index_list']:
                    valid_rows_mask.iloc[idx] = False
            
            # Manual check for Education values regardless of expectation result
            for idx, value in enumerate(df['Education']):
                if str(value) not in ["Graduate", "Not Graduate"]:
                    logger.info(f"Manually found invalid Education value at index {idx}: {value}")
                    valid_rows_mask.iloc[idx] = False
            
            # Calculate valid_rate for Education
            unexpected_count = len(education_result.result.get('unexpected_index_list', []))
            total_count = education_result.result.get('element_count', len(df))
            valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
            
            validation_results['Education'] = {
                'invalid_count': unexpected_count,
                'valid_rate': valid_rate,
                'error': str(education_result.exception_info) if not education_result.success else None
            }
            
            # Property_Area validation
            property_area_result = batch.validate(
                gx.expectations.ExpectColumnValuesToBeInSet(
                    column="Property_Area", value_set=["Urban", "Semiurban", "Rural"], mostly=1.0
                )
            )
            # Update valid_rows_mask based on this validation
            if not property_area_result.success and 'unexpected_index_list' in property_area_result.result:
                for idx in property_area_result.result['unexpected_index_list']:
                    valid_rows_mask.iloc[idx] = False
            
            # Calculate valid_rate for Property_Area
            unexpected_count = len(property_area_result.result.get('unexpected_index_list', []))
            total_count = property_area_result.result.get('element_count', len(df))
            valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
            
            validation_results['Property_Area'] = {
                'invalid_count': unexpected_count,
                'valid_rate': valid_rate,
                'error': str(property_area_result.exception_info) if not property_area_result.success else None
            }
            
            # Numeric fields check
            numeric_fields = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
            for field in numeric_fields:
                if field in df.columns:
                    numeric_result = batch.validate(
                        gx.expectations.ExpectColumnValuesToBeOfType(
                            column=field, type_="float64", mostly=1.0
                        )
                    )
                    # Update valid_rows_mask based on this validation
                    if not numeric_result.success and 'unexpected_index_list' in numeric_result.result:
                        for idx in numeric_result.result['unexpected_index_list']:
                            valid_rows_mask.iloc[idx] = False
                    
                    # Calculate valid_rate for this numeric field
                    unexpected_count = len(numeric_result.result.get('unexpected_index_list', []))
                    total_count = numeric_result.result.get('element_count', len(df))
                    valid_rate = (total_count - unexpected_count) / total_count if total_count > 0 else 0
                    
                    validation_results[field+'_type'] = {
                        'invalid_count': unexpected_count,
                        'valid_rate': valid_rate,
                        'error': str(numeric_result.exception_info) if not numeric_result.success else None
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
        """Generate report and alert and send to Microsoft Teams"""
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
                
                # Send alert to Microsoft Teams
                criticality = validation_info['statistics']['criticality']
                error_rate = validation_info['statistics']['error_rate']
                file_name = validation_info['file_name']
                
                # Get webhook URL from Airflow Variables
                teams_webhook_url = get_teams_webhook_url()
                
                if teams_webhook_url:
                    try:
                        # Create Teams message card
                        teams_message = {
                            "@type": "MessageCard",
                            "@context": "http://schema.org/extensions",
                            "themeColor": "0076D7",
                            "summary": f"Data Quality Alert: {criticality} issues in {file_name}",
                            "sections": [{
                                "activityTitle": f"🚨 Data Quality Alert: {criticality} issues detected",
                                "activitySubtitle": f"File: {file_name} | Error Rate: {error_rate:.2%}",
                                "facts": [
                                    {"name": "Total Rows", "value": validation_info['statistics']['total_rows']},
                                    {"name": "Valid Rows", "value": validation_info['statistics']['valid_rows']},
                                    {"name": "Invalid Rows", "value": validation_info['statistics']['invalid_rows']},
                                    {"name": "Criticality", "value": criticality},
                                    {"name": "Timestamp", "value": datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                                ],
                                "markdown": True
                            }]
                        }
                        
                        # Add problem fields section if there are issues
                        problem_fields = []
                        for column, result in validation_info['validation_results'].items():
                            if result['invalid_count'] > 0:
                                problem_fields.append({
                                    "name": column, 
                                    "value": f"Invalid: {result['invalid_count']} | Valid Rate: {result['valid_rate']:.2%}"
                                })
                        
                        if problem_fields:
                            teams_message["sections"].append({
                                "title": "Problem Fields",
                                "facts": problem_fields[:10],  # Limit to top 10 issues
                                "markdown": True
                            })
                        
                        # Post to Teams
                        response = requests.post(
                            teams_webhook_url,
                            json=teams_message,
                            headers={"Content-Type": "application/json"}
                        )
                        
                        if response.status_code == 200:
                            logger.info(f"Successfully sent Teams alert for {file_name}")
                        else:
                            logger.error(f"Failed to send Teams alert. Status code: {response.status_code}, Response: {response.text}")
                    
                    except Exception as e:
                        logger.error(f"Error sending Teams alert: {str(e)}")
                else:
                    logger.warning("Teams webhook URL not configured. Skipping Teams alert.")
                    logger.warning(f"ALERT: {criticality} data quality issues detected in {file_name}")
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