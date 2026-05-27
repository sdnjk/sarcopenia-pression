# HRS Machine Learning Prediction Web App

This repository contains a Streamlit-based web application for deploying the final machine-learning prediction model.

## Overview

The web app supports:

- Loading the trained best model
- Displaying the best model information and model parameters
- Manual input of clinical or research variables for individual prediction
- Batch prediction by uploading CSV or Excel files
- Visualization of variable-level risk contribution using a waterfall plot
- Downloading prediction results and variable contribution results

## Repository Structure

```text
HRS_Model_App/
├── app_streamlit_best_model_manual_waterfall.py
├── best_model_bundle.joblib
├── best_model_info.json
├── best_model_summary.csv
├── best_model_readme.txt
├── requirements.txt
└── README.md
```

## Required Files

Please keep the following files in the same directory as the Streamlit app:

- `app_streamlit_best_model_manual_waterfall.py`
- `best_model_bundle.joblib`
- `best_model_info.json`
- `best_model_summary.csv`
- `best_model_readme.txt`

## Local Deployment

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app_streamlit_best_model_manual_waterfall.py
```

## Online Deployment with Streamlit Community Cloud

1. Create a new GitHub repository.
2. Upload all files in this project folder.
3. Go to Streamlit Community Cloud.
4. Select the GitHub repository.
5. Set the main file path as:

```text
app_streamlit_best_model_manual_waterfall.py
```

6. Click **Deploy**.

## Input Data Format

For batch prediction, upload a CSV or Excel file containing the same predictor variables used during model training.

For manual prediction, input each variable directly in the web interface.

## Output

The application provides:

- Predicted class or outcome
- Predicted probability, if supported by the model
- Batch prediction table
- Variable contribution table
- Waterfall plot showing variable-level risk contribution

## Suggested Manuscript Description

An online prediction tool was developed based on the final machine-learning model and deployed using Streamlit. The tool supports individual prediction, batch prediction, and visualization of variable-level risk contribution. The source code and model files are available in the GitHub repository, and the deployed web application is accessible through the Streamlit Community Cloud URL.

## Notes

This web application is intended for academic research use. Clinical interpretation should be performed together with professional judgment and external validation.
