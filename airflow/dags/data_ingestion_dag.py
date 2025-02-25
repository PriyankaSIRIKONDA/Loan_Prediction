import logging
from datetime import datetime, timedelta
import pandas as pd
import great_expectations as ge
import random
import os
import json
from pathlib import Path
from airflow.decorators import dag, task
from airflow.utils.dates import days_ago
from great_expectations.dataset import PandasDataset

BASE_PATH = "/mnt/c/Users/Acer/Desktop/loan_pred_dataset"
RAW_DATA_PATH = os.path.join(BASE_PATH, "split_data")
GOOD_DATA_PATH = os.path.join(BASE_PATH, "good_data")
BAD_DATA_PATH = os.path.join(BASE_PATH, "bad_data")
REPORTS_PATH = os.path.join(BASE_PATH, "reports")

# Create directories
for path in [RAW_DATA_PATH, GOOD_DATA_PATH, BAD_DATA_PATH, REPORTS_PATH]:
    try:
        if not os.path.exists(path):
            os.makedirs(path, mode=0o755, exist_ok=True)
            logging.info(f"Created directory: {path}")
        else:
            if not os.access(path, os.R_OK | os.W_OK):
                logging.error(f"Directory not accessible: {path}")
                raise Exception(f"Directory not accessible: {path}")
            logging.info(f"Directory exists and is accessible: {path}")
    except Exception as e:
        logging.error(f"Error setting up directory {path}: {str(e)}")
        raise

@dag(
    dag_id='loan_data_ingestion',
    description='Ingest and validate loan data files',
    tags=['loan', 'data_ingestion'],
    schedule=timedelta(minutes=5),
    start_date=days_ago(n=0, hour=1),
    max_active_runs=1
)
def loan_data_ingestion():
    
    @task
    def read_batch_files() -> list:
        files = [f for f in os.listdir(RAW_DATA_PATH) if f.endswith('.csv')]
        if not files:
            raise Exception("No files found in raw data folder")
        
        selected_files = files[:1000] if len(files) > 1000 else files
        batch_data = []
        
        for selected_file in selected_files:
            file_path = os.path.join(RAW_DATA_PATH, selected_file)
            df = pd.read_csv(file_path)
            logging.info(f'Processing file: {selected_file}')
            
            batch_data.append({
                'file_path': file_path,
                'selected_file': selected_file,
                'data': df.to_dict()
            })
        
        return batch_data

    @task
    def validate_batch_data(batch_info: list) -> list:
        """Validate batch of data using Great Expectations"""
        validated_batch = []
        
        for file_info in batch_info:
            df = pd.DataFrame.from_dict(file_info['data'])
            
            try:
                df['ApplicantIncome'] = pd.to_numeric(df['ApplicantIncome'], errors='coerce')
                df['LoanAmount'] = pd.to_numeric(df['LoanAmount'], errors='coerce')
            except Exception as e:
                logging.warning(f"Error converting numeric columns: {str(e)}")
            
            ge_df = ge.from_pandas(df)
            results = []
            
            # Validate everything
            results.append(ge_df.expect_column_values_to_not_be_null("Loan_ID"))
            results.append(ge_df.expect_column_values_to_be_in_set("Gender", ["Male", "Female"]))
            results.append(ge_df.expect_column_values_to_be_in_set("Married", ["Y", "N"]))
            results.append(ge_df.expect_column_values_to_be_in_set("Education", ["Graduate", "Not Graduate"]))
            results.append(ge_df.expect_column_values_to_be_in_set("Property_Area", ["Urban", "Semiurban", "Rural"]))
            results.append(ge_df.expect_column_values_to_be_between("ApplicantIncome", min_value=0, mostly=0.95))
            results.append(ge_df.expect_column_values_to_be_between("LoanAmount", min_value=0, mostly=0.95))
            
            total_rows = len(df)
            valid_rows_mask = pd.Series(True, index=df.index)
            
            for result in results:
                if not result.success:
                    column_name = result.expectation_config['kwargs'].get('column')
                    if 'expect_column_values_to_not_be_null' in str(result.expectation_config):
                        valid_rows_mask &= ~df[column_name].isna()
                    elif 'expect_column_values_to_be_in_set' in str(result.expectation_config):
                        valid_set = result.expectation_config['kwargs'].get('value_set')
                        valid_rows_mask &= df[column_name].isin(valid_set)
                    elif 'expect_column_values_to_be_between' in str(result.expectation_config):
                        min_value = result.expectation_config['kwargs'].get('min_value')
                        numeric_col = pd.to_numeric(df[column_name], errors='coerce')
                        valid_rows_mask &= (numeric_col >= min_value)
            
            valid_rows = sum(valid_rows_mask)
            invalid_rows = total_rows - valid_rows
            
            validated_batch.append({
                **file_info,
                'validation_results': {
                    'results': results,
                    'success': all(result.success for result in results),
                    'valid_rows_mask': valid_rows_mask
                },
                'statistics': {
                    'total_rows': total_rows,
                    'valid_rows': valid_rows,
                    'invalid_rows': invalid_rows,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
            })
        
        return validated_batch

    @task
    def send_batch_alerts(validation_batch: list) -> list:
        """Generate reports only for files with invalid rows"""
        for validation_info in validation_batch:
            stats = validation_info['statistics']
            file_name = validation_info['selected_file']
            
            # Only generate reports for files with invalid rows
            if stats['invalid_rows'] > 0:
                error_rate = stats['invalid_rows'] / stats['total_rows']
                criticality = "HIGH" if error_rate > 0.5 else "MEDIUM" if error_rate > 0.2 else "LOW"
                
                # Generate report
                report = {
                    'file_name': file_name,
                    'statistics': stats,
                    'criticality': criticality,
                    'error_rate': f"{error_rate:.2%}",
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                
                report_path = os.path.join(REPORTS_PATH, f"{file_name}_report.json")
                with open(report_path, 'w') as f:
                    json.dump(report, f, indent=4)
                
                logging.info(f"Data Quality Alert - {criticality} Criticality for file {file_name}")
            else:
                logging.info(f"File {file_name} has no invalid rows - skipping report generation")
        
        return validation_batch

    @task
    def save_batch_files(validation_batch: list) -> None:
        """Split and save batch of files"""
        for validation_info in validation_batch:
            df = pd.DataFrame.from_dict(validation_info['data'])
            file_path = validation_info['file_path']
            file_name = validation_info['selected_file']
            valid_rows_mask = validation_info['validation_results']['valid_rows_mask']
            
            # Split data
            good_data = df[valid_rows_mask]
            bad_data = df[~valid_rows_mask]
            
            base_name = os.path.splitext(file_name)[0]
            
            # Save good data
            if len(good_data) > 0:
                good_file_path = os.path.join(GOOD_DATA_PATH, f"{base_name}_good.csv")
                good_data.to_csv(good_file_path, index=False)
                logging.info(f"Saved {len(good_data)} good rows to {good_file_path}")
            
            # Save bad data
            if len(bad_data) > 0:
                bad_file_path = os.path.join(BAD_DATA_PATH, f"{base_name}_bad.csv")
                bad_data.to_csv(bad_file_path, index=False)
                logging.info(f"Saved {len(bad_data)} bad rows to {bad_file_path}")
            
            # Delete original file
            if os.path.exists(file_path):
                os.remove(file_path)
                logging.info(f"Removed original file: {file_path}")

    # Define task dependencies
    batch_info = read_batch_files()
    validation_batch = validate_batch_data(batch_info)
    alerted_batch = send_batch_alerts(validation_batch)
    save_batch_files(alerted_batch)

loan_data_ingestion_dag = loan_data_ingestion() 