# Customer Satisfaction MLOps Pipeline

An end-to-end machine learning project that uses **ZenML** to orchestrate a customer review-score prediction workflow, **MLflow** to track experiments and metrics, and **FastAPI** to expose the trained model through a prediction endpoint.

The project demonstrates a modular ML workflow: data ingestion, preprocessing, train/test splitting, model training, evaluation, experiment tracking, and local model serving.

## Project Overview

The pipeline uses an Olist e-commerce dataset and trains a **Linear Regression** model to predict the `review_score` target from numeric order, payment, and product-related features.

## Workflow

1. **Data ingestion** – loads the CSV dataset into a pandas DataFrame.
2. **Preprocessing** – removes selected timestamp columns, fills missing product-dimension values with their medians, handles missing review comments, and keeps numeric features.
3. **Train/test split** – separates the target (`review_score`) from the features and creates an 80/20 split with a fixed random state.
4. **Model training** – trains a Scikit-learn `LinearRegression` model.
5. **Evaluation** – calculates Mean Squared Error (MSE) and R² on the test set.
6. **Experiment tracking** – uses the active ZenML MLflow experiment tracker and logs model metrics.
7. **Model serving** – loads the trained model from the ZenML artifact store and serves predictions with FastAPI.

## Tech Stack

- **Python**
- **Pandas** and **NumPy** – data handling and preprocessing
- **Scikit-learn** – model training, train/test splitting, and evaluation
- **ZenML** – pipeline orchestration, steps, and artifact management
- **MLflow** – experiment tracking, metric logging, and model autologging
- **FastAPI** and **Pydantic** – prediction API and request validation
- **Uvicorn** – local API server

## Repository Structure

```text
.
├── data/
│   └── olist_customers_dataset.csv
├── deployment/
│   ├── main.py
│   └── model_loader.py
├── pipelines/
│   └── training_pipeline.py
├── src/
│   ├── data_cleaning.py
│   ├── evaluation.py
│   └── model_dev.py
├── steps/
│   ├── clean_data.py
│   ├── config.py
│   ├── evaluation.py
│   ├── ingest_data.py
│   └── model_train.py
├── run_pipeline.py
├── experiment_tracker_command.txt
└── test_model_loader.py
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Zidanselawi/Customer-Satisfaction-MLOps-Pipeline.git
cd Customer-Satisfaction-MLOps-Pipeline
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn zenml mlflow fastapi "uvicorn[standard]" pydantic typing-extensions
```

Install the ZenML MLflow integration:

```bash
zenml integration install mlflow
```

> For a reproducible setup, dependency versions should be pinned in a project requirements file. This repository does not currently include a `requirements.txt`.

## Run the Training Pipeline

Before running, open `run_pipeline.py` and update the `data_path` argument so it points to the dataset location on your machine.

Then run:

```bash
python run_pipeline.py
```

The training pipeline is defined in `pipelines/training_pipeline.py` and is composed of the ingestion, cleaning, training, and evaluation steps.

## Experiment Tracking with MLflow

The project configures an MLflow experiment tracker through the active ZenML stack. The training step enables Scikit-learn autologging, while the evaluation step logs MSE and R² metrics.

To inspect or configure the stack, use:

```bash
zenml stack describe
```

The repository includes additional setup notes in `experiment_tracker_command.txt`. The MLflow tracking UI must use the tracking URI reported by the active ZenML experiment tracker.

## Run the Prediction API

The FastAPI application is defined in `deployment/main.py`. It exposes:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health-style message confirming that the API is running |
| POST | `/predict` | Accepts customer/order feature values and returns a predicted review score |

Start the local API server from the repository root:

```bash
uvicorn deployment.main:app --reload
```

Open the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

Example request body for `POST /predict`:

```json
{
  "payment_sequential": 1,
  "payment_installments": 2,
  "payment_value": 100.0,
  "price": 80.0,
  "freight_value": 20.0,
  "product_name_lenght": 40,
  "product_description_lenght": 200,
  "product_photos_qty": 3,
  "product_weight_g": 500,
  "product_length_cm": 20,
  "product_height_cm": 10,
  "product_width_cm": 15
}
```

Example response shape:

```json
{
  "predicted_review_score": 4.0
}
```

The value above illustrates the response format only; it is not a reported model result.

**Important:** the API loads the model from the ZenML artifact `train_pipeline::train_model::output`. Run the training pipeline first, and make sure the API process uses the same accessible ZenML store/stack that contains that artifact.

## Evaluation

The current evaluation step reports:

- **MSE (Mean Squared Error)**
- **R² (Coefficient of Determination)**

Actual metric values are not included here because no verified evaluation results are documented in the repository.

## Current Scope and Future Improvements

- Add a pinned `requirements.txt` for reproducible installation.
- Replace the machine-specific dataset path with a configurable command-line argument or environment variable.
- Add automated tests for preprocessing, training, and API validation.
- Document measured evaluation results and add model-performance visualizations.
- Add input validation and safeguards for unexpected or out-of-range feature values.
- Prepare a clean deployment configuration for a hosted environment.

## Author

**Zidan Selawi**

- GitHub: [@Zidanselawi](https://github.com/Zidanselawi)
