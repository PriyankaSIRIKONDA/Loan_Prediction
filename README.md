# Loan Prediction Data Science Project

This project implements a loan prediction machine learning application with the following components:
- Data ingestion pipeline (Airflow DAG)
- Prediction pipeline (Airflow DAG)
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

1. Split the dataset into smaller files for ingestion:
```bash
python dataset_prep/split_dataset.py --input_file ./loan_data_test.csv --output_dir ./raw_data --entries_per_file 10
```

## Running the Application

### 1. Start the FastAPI service

```bash
# Start the API server
cd api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Access the API documentation at http://localhost:8000/docs


### 2. Run Airflow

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

The two main DAGs are:
- `loan_data_ingestion`: Reads, validates, and processes data files
- `loan_prediction`: Makes predictions on good data using the API

### 3. Start the Streamlit UI

```bash
conda activate dsp_project
# Start the Streamlit application
cd ui
streamlit run app.py
```

Access the Streamlit UI at http://localhost:8501

## Components

### Data Ingestion DAG

This DAG runs every minute and performs:
1. Reading a random file from the raw_data folder
2. Validating data quality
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

### Streamlit UI

The UI provides the following features:

1. **Make Prediction Page**:
   - A form to input loan application details for single prediction
   - An upload section for CSV files to make batch predictions
   - Displays prediction results with probability scores
   - Visualizes key features that influenced the prediction

2. **Past Predictions Page**:
   - Date range selector to filter predictions by time period
   - Source selector to filter by prediction source (webapp, scheduled, or all)
   - Interactive table of past predictions with sorting and filtering
   - Detailed view of prediction features when clicking on a specific prediction

3. **Data Quality Dashboard** WIP:
   - Overview of data quality metrics across ingested files
   - Visualization of common data quality issues
   - Trend analysis of data quality over time

To use the UI:
1. Ensure the API is running (http://localhost:8000)
2. Start the UI with `streamlit run app.py`
3. Navigate between pages using the sidebar
4. For batch predictions, ensure your CSV has the required columns (matching the single prediction form fields)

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

## Microsoft Teams Alerting (Airflow Integration)

The Airflow data ingestion DAG can send data quality alerts directly to a Microsoft Teams channel using an incoming webhook. This helps you stay informed about data quality issues in real time.

### Setup Steps

1. **Create a Teams Incoming Webhook:**
   - In Microsoft Teams, go to the channel where you want to receive alerts.
   - Click the “...” next to the channel name > “Connectors” > “Incoming Webhook”.
   - Name your webhook (e.g., “Airflow Data Quality Alerts”) and copy the generated URL.

2. **Set the Webhook URL in Airflow:**
   - Open the Airflow web UI (http://localhost:8080).
   - Go to “Admin” > “Variables”.
   - Add a new variable:
     - **Key:** `teams_webhook_url`
     - **Value:** *(paste your Teams webhook URL here)*

**Result:**
Whenever the data ingestion DAG detects data quality issues, a message will be sent to your Teams channel automatically.

## Grafana Setup and Login (with Docker)

Grafana is a powerful tool for visualizing and monitoring your database or Airflow metrics. You can run Grafana easily using Docker.

### 1. Start Grafana with Docker
```bash
docker run -d -p 3000:3000 --name=grafana grafana/grafana
```
- This will start Grafana and make it accessible at [http://localhost:3000](http://localhost:3000).

### 2. Login to Grafana
- Open your browser and go to [http://localhost:3000](http://localhost:3000).
- Default credentials:
  - **Username:** `admin`
  - **Password:** `admin`
- You'll be prompted to change the password on first login.

### 3. Add a Data Source
- Click "Configuration" (gear icon) > "Data Sources" > "Add data source".
- Choose your database type (e.g., PostgreSQL).
- Enter your database connection details (host, port, database, user, password).

### 4. Import or Create Dashboards
- You can create your own dashboards or import community dashboards for PostgreSQL or Airflow.