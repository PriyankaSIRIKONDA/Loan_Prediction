# Loan Prediction Data Science Project

This project implements a loan prediction machine learning application with the following components:
- Data ingestion pipeline (Airflow DAG)
- Prediction pipeline (Airflow DAG)
- Data quality validation (Great Expectations)
- Model API (FastAPI)
- User Interface (Streamlit)
- PostgreSQL database for data storage

## Setup

### Prerequisites
- Python 3.10+
- Conda
- PostgreSQL database

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd dsp_project
```

2. Create and activate a Conda environment:
```bash
conda create -n dsp_project python=3.10
conda activate dsp_project
```

3. Install dependencies:
```bash
# Install primary dependencies
pip install -r requirements.txt

# Install Airflow separately
pip install apache-airflow==2.8.2 --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.8.2/constraints-3.10.txt
```

4. Create directories:
```bash
mkdir -p raw_data good_data bad_data reports
```

5. Set up the PostgreSQL database:
```bash
# Create database (using psql or your preferred PostgreSQL client)
CREATE DATABASE loan_prediction;

# Initialize the database schema
python -m database.database
```

## Data Preparation

1. Introduce errors to the test dataset:
```bash
python dataset_prep/dataset_errors.py --input_file ./loan_data_test.csv --output_file ./loan_data_with_errors.csv
```

2. Split the dataset into smaller files for ingestion:
```bash
python dataset_prep/split_dataset.py --input_file ./loan_data_with_errors.csv --output_dir ./raw_data --entries_per_file 10
```

## Running the Application

### 1. Start the FastAPI service

```bash
# Start the API server
cd api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Access the API documentation at http://localhost:8000/docs


### 2. Run Airflow *WIP*

In a new terminal:
```bash
# Initialize Airflow database
conda activate dsp_project
export AIRFLOW_HOME=$(pwd)/airflow
airflow db init

# Create Airflow user
airflow users create \
    --username admin \
    --password admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com

# Start Airflow webserver
airflow webserver --port 8080
```

In another terminal:
```bash
conda activate dsp_project
export AIRFLOW_HOME=$(pwd)/airflow
airflow scheduler
```

Access Airflow UI at http://localhost:8080

## Components

### Data Ingestion DAG

This DAG runs every minute and performs:
1. Reading a random file from the raw_data folder
2. Validating data quality using Great Expectations
3. Saving statistics about the data to the database
4. Generating reports and alerts for data with issues
5. Splitting and saving data based on quality (good_data or bad_data folders)

### Prediction DAG

This DAG runs every 2 minutes and performs:
1. Checking for new files in the good_data folder
2. Making predictions on new files by calling the model API
3. Tracking processed files to avoid reprocessing

### FastAPI Service

The API provides the following endpoints:
- `POST /predict`: Make predictions for one or more loan applications
- `GET /past-predictions`: Get past predictions with filtering options
- `POST /save-data-quality`: Save data quality issues to the database

### Streamlit UI *WIP*

The UI provides two main pages:
1. **Make Prediction**: For making single and batch predictions
2. **Past Predictions**: For viewing past predictions with filtering options

## Directory Structure

- `airflow/dags/`: Airflow DAG definitions
- `api/`: FastAPI application for model serving
- `database/`: Database models and connection code
- `dataset_prep/`: Scripts for dataset preparation
- `models/`: Machine learning model code
- `ui/`: Streamlit UI application
- `raw_data/`: Raw data files for ingestion
- `good_data/`: Valid data after quality checks
- `bad_data/`: Invalid data after quality checks
- `reports/`: Data quality reports and statistics