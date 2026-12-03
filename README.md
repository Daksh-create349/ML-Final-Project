# Retain — Mobile App Uninstall Predictor

**Case Study No. 86** · **Module V — Supervised Learning: Classification**  
**Course:** Machine Learning Fundamentals · **Institution:** ITM Skills University

**Live Application:** [https://retain-uninstall-predictor.streamlit.app/](https://retain-uninstall-predictor.streamlit.app/)  
**Source Repository:** [https://github.com/Daksh-create349/ML-Final-Project](https://github.com/Daksh-create349/ML-Final-Project)

---

## Overview

**Retain** is a Streamlit web application built on a pre-trained Scikit-Learn **Logistic Regression** pipeline (`StandardScaler` + `LogisticRegression`) to estimate the 30-day probability that a mobile application user will uninstall the app.

The dashboard enables product and retention teams to evaluate behavioral signals in real time and tune alert sensitivity via an interactive decision threshold without retraining the underlying model.

---

## Application Screenshots

### 1. Main Dashboard — Baseline Prediction (`Safe`)
Default view initialized with dataset median values (`28.00%` predicted uninstall probability, classified as **Safe** under the recommended `30%` alert threshold), paired with the sidebar **Alert threshold** slider.

![Retain Main Dashboard — Baseline Safe State](assets/screenshots/dashboard-safe.png)

### 2. Alert Triggered & Threshold Sensitivity Comparison (`At Risk`)
Loading the `41%` borderline user profile (`41.02%` predicted probability) switches the status to **At Risk** at the `30%` threshold while the expanded **Compare alert thresholds** section demonstrates how the same fixed probability flips to **Below threshold** at `50%` and `70%`.

![Retain Dashboard — At Risk and Threshold Comparison](assets/screenshots/dashboard-at-risk-comparison.png)

### 3. Model Performance & Validation Comparison
Expanded **Model performance and data** section showing held-out test results at the `30%` threshold alongside the full validation comparison across `30%`, `50%`, and `70%`.

![Retain Model Performance and Validation Results](assets/screenshots/model-performance.png)

### 4. Responsive Mobile Layout
Adaptive single-column layout at `390px` viewport width with collapsible sidebar controls and zero horizontal overflow.

![Retain Mobile Responsive View](assets/screenshots/mobile-view.png)

---

## Problem Statement

Mobile product teams need early visibility into users likely to uninstall within the next 30 days so they can review friction points and offer proactive assistance.

Given five observed user engagement and app-stability metrics, the application computes:
1. A continuous **30-day uninstall probability** via `predict_proba()`.
2. A binary risk classification controlled by an interactive **Alert threshold** (`0%` to `100%`):
   - `probability >= threshold` → **At Risk**
   - `probability < threshold` → **Safe** (below alert threshold)

Changing the threshold in the sidebar immediately updates the risk label and visual marker while keeping the predicted probability unchanged.

---

## Key Features

- **Pre-Trained Pipeline Inference:** Loads `Model/uninstall_model.pkl` once via `@st.cache_resource` and `joblib`, preserving the saved feature ordering and `StandardScaler` preprocessing inside the pipeline.
- **Interactive Threshold Control:** Sidebar `st.slider()` from `0%` to `100%` (`1%` step) defaulting to the model's recommended `30%` (`0.30`) threshold, with a one-click restore button whenever modified.
- **Validated User Activity Inputs:** Five constrained numeric inputs with dataset-derived bounds, units, and explanatory tooltips, preventing negative or invalid entries.
- **One-Click Presets & Reset:**
  - **Reset inputs:** Restores dataset median values (`28.00%` predicted risk).
  - **Load 41% example:** Loads `Dataset.csv` row `#342` (`41.02%`), which flips between `30%` and `50%`.
  - **Load 52% example:** Loads `Dataset.csv` row `#140` (`52.07%`), which flips between `50%` and `70%`.
- **Visual Probability Gauge:** Displays predicted probability using `st.metric()` alongside a proportional progress bar and live alert threshold marker.
- **Multi-Threshold Sensitivity Comparison:** Side-by-side comparison showing how the active user's fixed probability is classified at `30%`, `50%`, and `70%`.
- **Transparent Model Reporting:** Separates validation metrics (used for threshold selection) from held-out test metrics and discloses synthetic data limitations.

---

## Dataset & Feature Specification

The model was trained and evaluated in [`data/uninstalled.ipynb`](data/uninstalled.ipynb) using [`data/Dataset.csv`](data/Dataset.csv):

- **Total Records:** `800` synthetic mobile app users (`0` missing values, `0` duplicates)
- **Target Variable (`uninstalled`):** `497` retained (`0`), `303` uninstalled (`1`)
- **Train / Validation / Test Split:** Stratified `60%` train (`480`) / `20%` validation (`160`, including `61` uninstalls) / `20%` test (`160`)

| Feature | Unit | App Input Range | Dataset Min | Dataset Median | Dataset Mean | Dataset Max |
|---|---|---:|---:|---:|---:|---:|
| `sessions_per_week` | count / week | `0` – `60` | `0` | `6` | `6.34` | `26` |
| `avg_session_length` | minutes | `0.00` – `180.00` | `1.04` | `5.99` | `7.16` | `30.05` |
| `notification_open_rate` | percentage (`%`) | `0.00` – `100.00` | `0.08%` | `19.57%` | `24.27%` | `84.38%` |
| `days_since_install` | days | `0` – `3650` | `7` | `101` | `178.53` | `1095` |
| `crash_count` | crashes | `0` – `100` | `0` | `0` | `0.95` | `14` |

---

## Machine Learning Pipeline & Evaluation

### Saved Model Bundle (`Model/uninstall_model.pkl`)
The Joblib artifact stores a dictionary containing:
- `model`: `Pipeline(steps=[('standardscaler', StandardScaler()), ('logisticregression', LogisticRegression(max_iter=1000))])`
- `threshold`: `0.3`
- `features`: `['sessions_per_week', 'avg_session_length', 'notification_open_rate', 'days_since_install', 'crash_count']`

### Validation Set Comparison (`160` validation users, `61` uninstalls)

| Threshold | Flagged | Below Threshold | Accuracy | Recall | Precision | F2 Score |
|---|---:|---:|---:|---:|---:|---:|
| **`0.30` (Recommended)** | `82` | `78` | `79.38%` | `90.16%` | `67.07%` | `0.8436` |
| `0.50` | `56` | `104` | `84.38%` | `75.41%` | `82.14%` | `0.7667` |
| `0.70` | `27` | `133` | `75.00%` | `39.34%` | `88.89%` | `0.4428` |

### Held-Out Test Set Results (`160` test users)

| Metric | At `0.30` (Recommended) | At `0.50` (Default) |
|---|---:|---:|
| **Accuracy** | `75.62%` | `79.38%` |
| **Recall** | `86.67%` | `73.33%` |
| **Precision** | `62.65%` | — |

### Why `0.30` (`30%`) Is Recommended
- **Higher Recall & F2 Score:** On the validation set, `0.30` achieved the highest recall (`90.16%`, catching `55` of `61` uninstalling users) and the highest F2 score (`0.8436`), which weights recall more heavily than precision.
- **False-Alert Trade-off:** Lowering the threshold from `0.50` to `0.30` increases validation false alerts from `10` to `27` and lowers validation accuracy from `84.38%` to `79.38%`, giving the product team more intervention opportunities when outreach capacity permits.
- **Context-Specific Choice:** `0.30` is the recommended choice among the three evaluated thresholds for this synthetic dataset rather than a universally optimal cutoff. Detailed analysis is also documented in [`report/Threshold_Justification.pdf`](report/Threshold_Justification.pdf) and [`report/Threshold_Justification.docx`](report/Threshold_Justification.docx).

---

## Project Structure

```text
ML Final Project/
├── .streamlit/
│   └── config.toml                 # Light theme palette and headless server configuration
├── assets/
│   ├── screenshots/                # Application UI screenshots used in documentation
│   │   ├── dashboard-at-risk-comparison.png
│   │   ├── dashboard-safe.png
│   │   ├── mobile-view.png
│   │   └── model-performance.png
│   └── style.css                   # Custom typography, card layout, bar, and responsive CSS
├── data/
│   ├── Dataset.csv                 # 800-row synthetic user engagement dataset
│   └── uninstalled.ipynb           # Exploratory analysis, training, validation & test evaluation
├── Model/
│   └── uninstall_model.pkl         # Pre-trained StandardScaler + LogisticRegression bundle
├── Cell SS/                        # Executed Jupyter Notebook cell screenshots
├── report/
│   ├── Final_Presentation.pdf
│   ├── Final_Presentation.pptx
│   ├── Final_Report.docx
│   ├── Final_Report.pdf
│   ├── Threshold_Justification.docx
│   └── Threshold_Justification.pdf
├── app.py                          # Streamlit application entry point
├── requirements.txt                # Compatible Python package requirements
├── README.md                       # Project documentation
└── .gitignore                      # Git ignore rules
```

---

## Local Setup & Execution

### Prerequisites
- Python `3.11+`
- `pip`

### 1. Clone the repository
```bash
git clone https://github.com/Daksh-create349/ML-Final-Project.git
cd ML-Final-Project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

If `streamlit` is not on your shell `PATH`:
```bash
python3 -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Deployment on Streamlit Community Cloud

The application is deployed at **[https://retain-uninstall-predictor.streamlit.app/](https://retain-uninstall-predictor.streamlit.app/)** from `Daksh-create349/ML-Final-Project` (`main` branch, `app.py`).

To deploy your own fork:
1. Push the repository to GitHub with `app.py`, `requirements.txt`, `.streamlit/config.toml`, `assets/style.css`, and `Model/uninstall_model.pkl`.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy** (`requirements.txt` uses `>=` bounds compatible with both Python `3.12`/`3.13` and `3.14` prebuilt wheels, and `app.py` handles cross-version unpickling warnings gracefully).

---

## Disclaimer

All training, validation, and test metrics were obtained from a synthetic dataset of `800` users (`data/Dataset.csv`) created for academic coursework (**Case Study No. 86**, ITM Skills University). Predictions are intended for demonstration only and do not establish real-world production churn performance.
