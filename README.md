# Retain — Mobile App Uninstall Predictor

Case Study No. 86  
Course: Machine Learning Fundamentals (Module V — Supervised Learning: Classification)  
Institution: ITM Skills University

## Overview

**Retain** is a Streamlit web application built on a pre-trained Scikit-Learn `LogisticRegression` pipeline (`StandardScaler` + `LogisticRegression`) to estimate the 30-day probability of a mobile app user uninstalling the application. Product teams can adjust the decision threshold in real time to tune alert sensitivity without retraining the model.

Edit the five activity values or load an example to see the prediction update. Use the **Alert threshold** slider in the sidebar to change when a user is flagged. Expand **Compare alert thresholds** or **Model performance and data** for more detail.

## Project Structure

```text
ML Final Project/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── style.css
├── data/
│   ├── Dataset.csv
│   └── uninstalled.ipynb
├── Model/
│   └── uninstall_model.pkl
├── report/
│   ├── Threshold_Justification.docx
│   └── Threshold_Justification.pdf
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Model & Features

`Model/uninstall_model.pkl` stores a dictionary with:
- `model`: Scikit-Learn `Pipeline(StandardScaler(), LogisticRegression(max_iter=1000))`
- `threshold`: `0.3` (recommended classification threshold among `[0.30, 0.50, 0.70]`)
- `features`:
  1. `sessions_per_week` (count)
  2. `avg_session_length` (minutes)
  3. `notification_open_rate` (percentage, 0–100%)
  4. `days_since_install` (days)
  5. `crash_count` (crashes)

Classification rule:
- `probability >= threshold` -> **At Risk**
- `probability < threshold` -> **Safe** (below the alert threshold)

> **Note:** Model metrics reported in the dashboard come from the executed notebook (`data/uninstalled.ipynb`) on an 800-user synthetic dataset and do not establish real-world predictive performance.

## Local Setup & Execution

```bash
pip install -r requirements.txt
streamlit run app.py
```

If `streamlit` is not on your `PATH`, run:

```bash
python3 -m streamlit run app.py
```

## Streamlit Community Cloud Deployment

App URL: [Retain on Streamlit Community Cloud](https://retain-uninstall-predictor.streamlit.app/)

1. Push this repository to GitHub, ensuring `app.py`, `requirements.txt`, `.streamlit/config.toml`, `assets/style.css`, and `Model/uninstall_model.pkl` are committed.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository and branch.
4. Set **Main file path** to `app.py`.
5. In **Advanced settings**, select Python 3.13 to match the runtime verified with the pinned dependencies, then click **Deploy**.
