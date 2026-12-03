from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
import streamlit as st

st.set_page_config(
    page_title="Retain — Mobile App Uninstall Predictor",
    layout="wide",
    initial_sidebar_state="auto",
)

BASE_DIR = Path(__file__).resolve().parent
STYLE_PATH = BASE_DIR / "assets" / "style.css"
MODEL_CANDIDATES = [
    BASE_DIR / "Model" / "uninstall_model.pkl",
    BASE_DIR / "models" / "uninstall_model.pkl",
]

# Baseline defaults derived from dataset medians (Dataset.csv, n=800)
BASELINE_INPUTS = {
    "sessions_per_week": 6,
    "avg_session_length": 5.99,
    "notification_open_rate": 19.57,
    "days_since_install": 101,
    "crash_count": 0,
}

# Actual Dataset.csv rows whose model probability falls in (0.30, 0.70)
# Row 342 -> 41.02% (flips between 0.30 and 0.50)
# Row 140 -> 52.07% (flips between 0.50 and 0.70)
BORDERLINE_PRESETS = {
    "borderline_41": {
        "sessions_per_week": 5,
        "avg_session_length": 5.82,
        "notification_open_rate": 19.50,
        "days_since_install": 53,
        "crash_count": 1,
    },
    "moderate_52": {
        "sessions_per_week": 4,
        "avg_session_length": 5.18,
        "notification_open_rate": 19.05,
        "days_since_install": 373,
        "crash_count": 1,
    },
}

# Verified executed results from data/uninstalled.ipynb
TEST_METRICS = {
    "sample_count": 160,
    "threshold": 0.30,
    "accuracy": 0.7562,
    "recall": 0.8667,
    "precision": 0.6265,
}

VALIDATION_COMPARISON = [
    {
        "threshold": 0.30,
        "flagged": 82,
        "safe": 78,
        "accuracy": 0.7938,
        "recall": 0.9016,
        "precision": 0.6707,
        "f2_score": 0.8436,
        "recommended": True,
    },
    {
        "threshold": 0.50,
        "flagged": 56,
        "safe": 104,
        "accuracy": 0.8438,
        "recall": 0.7541,
        "precision": 0.8214,
        "f2_score": 0.7667,
        "recommended": False,
    },
    {
        "threshold": 0.70,
        "flagged": 27,
        "safe": 133,
        "accuracy": 0.7500,
        "recall": 0.3934,
        "precision": 0.8889,
        "f2_score": 0.4428,
        "recommended": False,
    },
]

FEATURE_SPECS = {
    "sessions_per_week": {
        "label": "Sessions per week",
        "min": 0,
        "max": 60,
        "step": 1,
        "help": "Weekly app opens. Dataset range: 0 to 26 sessions per week.",
    },
    "avg_session_length": {
        "label": "Average session (min)",
        "min": 0.0,
        "max": 180.0,
        "step": 0.1,
        "help": "Historical average session length in minutes. Dataset range: 1.04 to 30.05 min.",
    },
    "notification_open_rate": {
        "label": "Notification open rate (%)",
        "min": 0.0,
        "max": 100.0,
        "step": 0.5,
        "help": "Percentage of push notifications opened (0 to 100%). Dataset range: 0.08% to 84.38%.",
    },
    "days_since_install": {
        "label": "Days since install",
        "min": 0,
        "max": 3650,
        "step": 1,
        "help": "Days elapsed since initial install. Dataset range: 7 to 1,095 days.",
    },
    "crash_count": {
        "label": "App crashes",
        "min": 0,
        "max": 100,
        "step": 1,
        "help": "Total recorded app crashes. Dataset range: 0 to 14 crashes.",
    },
}


def load_styles() -> None:
    """Inject custom stylesheet if present."""
    if STYLE_PATH.exists():
        st.html(STYLE_PATH)


def find_model_path() -> Path | None:
    """Locate the saved model file using relative workspace paths."""
    for candidate in MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


@st.cache_resource
def load_model_bundle(model_path_str: str) -> dict:
    """Load and validate the saved Scikit-Learn pipeline bundle."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=InconsistentVersionWarning)
        bundle = joblib.load(Path(model_path_str))
    if not isinstance(bundle, dict):
        raise ValueError("Model file must contain a dictionary with model, threshold, and features.")

    required_keys = {"model", "threshold", "features"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Saved model bundle is missing keys: {', '.join(sorted(missing))}")

    model = bundle["model"]
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError("Loaded model object does not expose predict_proba() and classes_.")

    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Positive uninstall class (1) was not found in model.classes_.")

    return {
        "model": model,
        "threshold": float(bundle["threshold"]),
        "features": list(bundle["features"]),
        "positive_index": classes.index(1),
    }


def init_session_state(recommended_threshold: float) -> None:
    """Initialize widget keys in session_state on first load."""
    if "alert_threshold" not in st.session_state:
        st.session_state["alert_threshold"] = round(recommended_threshold * 100)
    for feature_key, default_val in BASELINE_INPUTS.items():
        if feature_key not in st.session_state:
            st.session_state[feature_key] = default_val


def apply_input_values(values: dict) -> None:
    """Update all five input feature keys in session_state."""
    for key, val in values.items():
        st.session_state[key] = val


def restore_recommended_threshold(recommended_threshold: float) -> None:
    """Reset the decision threshold slider to the model's recommended value."""
    st.session_state["alert_threshold"] = round(recommended_threshold * 100)


def validate_inputs(user_inputs: dict, features: list[str]) -> tuple[bool, str]:
    """Ensure all required features exist, are finite, and are non-negative."""
    for feat in features:
        val = user_inputs.get(feat)
        spec = FEATURE_SPECS.get(feat)
        label = spec["label"] if spec else feat
        if val is None or not np.isfinite(val):
            return False, f"Enter a number for {label}."
        if spec:
            if val < spec["min"] or val > spec["max"]:
                return False, f"{label} must be between {spec['min']} and {spec['max']}."
        elif val < 0:
            return False, f"{label} cannot be negative."
    return True, ""


def render_header() -> None:
    st.html("""
        <header class="retain-hero">
            <div class="hero-copy">
                <p class="brand"><span class="brand-mark" aria-hidden="true"></span>Retain</p>
                <h1>App uninstall risk</h1>
                <p class="hero-description">Estimate the chance a user uninstalls in the next 30 days.</p>
            </div>
            <div class="hero-art" aria-hidden="true">
                <div class="hero-orbit"></div>
                <div class="hero-bars"><i></i><i></i><i></i><i></i><i></i><i></i></div>
            </div>
        </header>
    """)


def render_feature(key: str) -> int | float:
    spec = FEATURE_SPECS[key]
    return st.number_input(
        spec["label"],
        min_value=spec["min"],
        max_value=spec["max"],
        value=None,
        step=spec["step"],
        format="%d" if isinstance(spec["step"], int) else "%.2f",
        key=key,
        help=spec["help"],
    )


def render_inputs() -> dict:
    with st.container(key="behaviour_panel"):
        st.html("""
            <div class="panel-heading">
                <h2>User activity</h2>
                <p>Edit the five values or load an example.</p>
            </div>
        """)

        with st.container(key="presets"):
            baseline, example_41, example_52 = st.columns(3, gap="small")
            baseline.button(
                "Reset inputs", on_click=apply_input_values,
                args=(BASELINE_INPUTS,), use_container_width=True,
                help="Restore the dataset median values.",
            )
            example_41.button(
                "Load 41% example", on_click=apply_input_values,
                args=(BORDERLINE_PRESETS["borderline_41"],), use_container_width=True,
                help="Use this profile to see the flag change between 30% and 50%.",
            )
            example_52.button(
                "Load 52% example", on_click=apply_input_values,
                args=(BORDERLINE_PRESETS["moderate_52"],), use_container_width=True,
                help="Use this profile to see the flag change between 50% and 70%.",
            )

        inputs = {}
        with st.container(key="activity_fields"):
            for keys in (
                ("sessions_per_week", "avg_session_length"),
                ("notification_open_rate", "days_since_install"),
            ):
                for column, key in zip(st.columns(2, gap="medium"), keys):
                    with column:
                        inputs[key] = render_feature(key)
            inputs["crash_count"] = render_feature("crash_count")
        return inputs


def render_prediction(probability: float, threshold: float) -> None:
    flagged = probability >= threshold
    tone = "flagged" if flagged else "clear"
    status = "At Risk" if flagged else "Safe"
    with st.container(key=f"prediction_{tone}"):
        score_col, label_col = st.columns([2, 1], gap="small", vertical_alignment="center")
        score_col.metric("Uninstall probability", f"{probability:.2%}")
        label_col.html(
            f'<div class="result-status" role="status">'
            f'<span class="status status-{tone}">{status}</span></div>'
        )
        st.html(f"""
            <div class="bar" aria-hidden="true">
                <div class="bar-fill" style="width:{probability:.6%}"></div>
                <div class="bar-marker" style="left:{threshold:.0%}"></div>
            </div>
            <div class="bar-legend">
                <span><i class="legend-estimate"></i>Predicted risk</span>
                <span><i class="legend-threshold"></i>Alert threshold · {threshold:.0%}</span>
            </div>
        """)


def render_threshold_controls(recommended: float) -> float:
    with st.sidebar, st.container(key="threshold_controls"):
        threshold = st.slider(
            "Alert threshold",
            min_value=0, max_value=100, step=1, format="%d%%",
            key="alert_threshold",
            help="The app flags a user when the predicted probability reaches this threshold.",
        ) / 100
        st.html(
            f'<p class="threshold-note">Recommended · {recommended:.0%}. '
            'Lower values flag more users.</p>'
        )
        if threshold != recommended:
            st.button(
                f"Restore {recommended:.0%} threshold",
                on_click=restore_recommended_threshold, args=(recommended,),
            )
    return threshold


def render_comparison(probability: float, threshold: float) -> None:
    tiles = []
    for row in VALIDATION_COMPARISON:
        reference = row["threshold"]
        flagged = probability >= reference
        tone = "flagged" if flagged else "clear"
        status = "At risk" if flagged else "Below threshold"
        active = " comparison-active" if threshold == reference else ""
        tiles.append(f"""
            <div class="comparison-tile{active}">
                <strong>{reference:.0%}</strong>
                <span class="status status-{tone}">{status}</span>
            </div>
        """)
    st.html(f'<div class="comparison-grid">{"".join(tiles)}</div>')


def render_model_details() -> None:
    with st.expander("Model performance and data"):
        st.html(f"""
            <section class="model-details">
                <h3>Test results</h3>
                <p>{TEST_METRICS["sample_count"]} test users · {TEST_METRICS["threshold"]:.0%} alert threshold</p>
                <dl class="metrics-grid">
                    <div><dt>Accuracy</dt><dd>{TEST_METRICS["accuracy"]:.2%}<small>All predictions that were correct</small></dd></div>
                    <div><dt>Recall</dt><dd>{TEST_METRICS["recall"]:.2%}<small>Actual uninstalls the model flagged</small></dd></div>
                    <div><dt>Precision</dt><dd>{TEST_METRICS["precision"]:.2%}<small>Flagged users who uninstalled</small></dd></div>
                </dl>
                <h3 id="validation-title">Validation results by threshold</h3>
                <p>The 30% threshold caught 55 of 61 uninstalls and had the highest F2 score, which gives extra weight to recall.</p>
            </section>
        """)

        rows = []
        for row in VALIDATION_COMPARISON:
            recommended = ' class="recommended-row"' if row["recommended"] else ""
            label = " (recommended)" if row["recommended"] else ""
            rows.append(
                f'<tr{recommended}><th scope="row">{row["threshold"]:.0%}{label}</th>'
                f'<td>{row["flagged"]}</td><td>{row["safe"]}</td><td>{row["accuracy"]:.2%}</td>'
                f'<td>{row["recall"]:.2%}</td><td>{row["precision"]:.2%}</td><td>{row["f2_score"]:.4f}</td></tr>'
            )
        st.html(f"""
            <div class="table-scroll" tabindex="0" role="region" aria-labelledby="validation-title">
                <table class="model-table" aria-labelledby="validation-title">
                    <thead><tr>
                        <th scope="col">Threshold</th><th scope="col">Flagged</th><th scope="col">Below threshold</th>
                        <th scope="col">Accuracy</th><th scope="col">Recall</th>
                        <th scope="col">Precision</th><th scope="col">F2 score</th>
                    </tr></thead>
                    <tbody>{"".join(rows)}</tbody>
                </table>
            </div>
        """)
        st.caption(
            "The logistic regression model was trained and evaluated on 800 synthetic users "
            "using a 60% training, 20% validation and 20% test split."
        )


def main() -> None:
    load_styles()
    render_header()

    model_path = find_model_path()
    if model_path is None:
        st.error("The saved model is missing. Check that Model/uninstall_model.pkl is in the project.")
        st.stop()

    try:
        bundle = load_model_bundle(str(model_path))
    except Exception as exc:
        st.error(f"Unable to load the saved model: {exc}")
        st.stop()

    recommended = bundle["threshold"]
    features = bundle["features"]
    init_session_state(recommended)
    threshold = render_threshold_controls(recommended)
    probability = None

    with st.container(key="workspace"):
        inputs_col, result_col = st.columns([1.05, 1], gap="medium")
        with inputs_col:
            inputs = render_inputs()

        valid, error = validate_inputs(inputs, features)
        with result_col, st.container(key="risk_panel"):
            st.html("""
                <div class="panel-heading">
                    <h2>30-day prediction</h2>
                    <p>Updates when you edit the activity values.</p>
                </div>
            """)
            if not valid:
                st.error(error)
            else:
                try:
                    data = pd.DataFrame([inputs], columns=features)
                    probability = float(bundle["model"].predict_proba(data)[0][bundle["positive_index"]])
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

            if probability is not None:
                render_prediction(probability, threshold)
                st.caption("Use the sidebar to adjust the alert threshold.")

    with st.expander("Compare alert thresholds"):
        if probability is None:
            st.caption("Enter valid activity values to compare thresholds.")
        else:
            st.caption("See how each threshold classifies this user.")
            render_comparison(probability, threshold)

    render_model_details()
    st.html("""
        <footer class="retain-footer">
            <span>Case study 86 · ITM Skills University</span>
            <span>Synthetic data · For demonstration</span>
        </footer>
    """)


if __name__ == "__main__":
    main()
