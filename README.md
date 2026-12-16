Credit Ledger — Explainable Credit Risk Ass
An end-to-end Machine Learning web application that predicts loan default risk using a calibrated XGBoost pipeline, served through a FastAPI backend with a clean dark-themed web interface.

Live Demo

App URL: ((https://credit-ledger-iy89.onrender.com))
> *Note: Hosted on Render's free tier; initial load may take ~50 seconds to wake up.*

API Docs (Swagger UI): https://<your-render-url>/docs

Health Check: https://<your-render-url>/health

Key Features

End-to-End ML Pipeline: Includes data cleaning, outlier handling, ColumnTransformer preprocessing, and class imbalance handling (scale_pos_weight).

Calibrated Predictions: Uses CalibratedClassifierCV with XGBoost and an optimized decision threshold (best_threshold.pkl) to classify applications into Low Risk or High Risk.

FastAPI Backend: Validates incoming loan application data with Pydantic and exposes /predict and /health endpoints.

Interactive Web UI: Auto-calculates loan-to-income ratio and displays real-time risk assessments.

One-Click Deployment: Pre-configured for Render using render.yaml.

Project Structure

├── main.py                  # FastAPI server & API endpoints
├── credit_risk_model.pkl    # Trained & calibrated XGBoost pipeline
├── best_threshold.pkl       # Optimal classification threshold
├── requirements.txt         # Python dependencies
├── render.yaml              # Render Blueprint deployment config
├── .gitignore               # Ignored files (__pycache__, .venv, etc.)
└── static/                  # Frontend HTML/CSS/JS files


How to Run Locally

Clone the repository:

git clone https://github.com/Somkant07/credit-risk-app.git
cd credit-risk-app


Install dependencies:

pip install -r requirements.txt


Start the FastAPI server:

uvicorn main:app --reload


Open in your browser:

Web App: http://127.0.0.1:8000

API Docs: http://127.0.0.1:8000/docs

Deployment (Render)

This project includes a render.yaml Blueprint file. To deploy:

Push this repository to GitHub.

Log in to Render, click New + → Blueprint, and connect your repository.

Click Apply to automatically build and launch the service.
