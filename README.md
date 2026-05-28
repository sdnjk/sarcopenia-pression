# Depression Predictor for Older Patients with Chronic Illness

This repository contains a Streamlit web application for online prediction using the final best machine-learning model.

## Files

```text
app.py
best_model_bundle.joblib
best_model_info.json
best_model_summary.csv
best_model_readme.txt
requirements.txt
README.md
```

## Local deployment

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud deployment

1. Create a GitHub repository.
2. Upload all files in this folder.
3. Open Streamlit Community Cloud.
4. Select the GitHub repository.
5. Set the main file path to `app.py`.
6. Click Deploy.

## Functions

- Manual single-patient prediction from the sidebar
- Probability of depression output
- Local variable risk waterfall plot
- Batch CSV prediction
- Download of prediction results
- Display of best model, parameters, variables, and performance metrics

## Important note

All input variables must use the same numerical coding as the original training dataset.
