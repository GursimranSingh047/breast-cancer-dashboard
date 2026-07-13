"""
Breast Cancer Diagnostic Dashboard
====================================

A professional Streamlit application for exploring the Wisconsin Breast
Cancer Diagnostic dataset, training and comparing multiple classifiers,
and generating live diagnostic predictions with explainability, batch
scoring, and exportable reports.

Run with:
    streamlit run hy.py
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Imports
# --------------------------------------------------------------------------
import io
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Final

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from fpdf import FPDF

    PDF_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    PDF_AVAILABLE = False

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
DATA_PATH: Final[str] = "data.csv"
TARGET_COLUMN: Final[str] = "diagnosis"
DROPPED_COLUMNS: Final[list[str]] = ["id", "Unnamed: 32"]
DIAGNOSIS_MAP: Final[dict[str, int]] = {"M": 0, "B": 1}
DIAGNOSIS_LABELS: Final[dict[int, str]] = {0: "Malignant", 1: "Benign"}
TEST_SIZE: Final[float] = 0.2
RANDOM_STATE: Final[int] = 42
EXPECTED_FEATURE_COUNT: Final[int] = 30
TOP_N_FEATURES: Final[int] = 15

MALIGNANT_COLOR: Final[str] = "#ef4444"
BENIGN_COLOR: Final[str] = "#14b8a6"
DIAGNOSIS_COLOR_MAP: Final[dict[int, str]] = {0: MALIGNANT_COLOR, 1: BENIGN_COLOR}

PRIMARY_BLUE: Final[str] = "#1d4ed8"
LIGHT_BLUE: Final[str] = "#3b82f6"
TEAL: Final[str] = "#0d9488"
SLATE: Final[str] = "#475569"

PAGE_TITLE: Final[str] = "Breast Cancer Diagnostic Dashboard"
PAGE_ICON: Final[str] = "🧬"

HISTORY_KEY: Final[str] = "prediction_history"

MODEL_FACTORY: Final[dict[str, Callable[[], Any]]] = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
    "SVM (RBF Kernel)": lambda: CalibratedClassifierCV(
        SVC(random_state=RANDOM_STATE), ensemble=False
    ),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes": lambda: GaussianNB(),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=RANDOM_STATE),
}


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelResult:
    """Everything computed for a single trained model."""

    name: str
    model: Any
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    y_pred: np.ndarray
    y_proba: np.ndarray
    confusion: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    pr_precision: np.ndarray
    pr_recall: np.ndarray


@dataclass(frozen=True)
class TrainedBundle:
    """Container bundling the dataset, scaler, and every trained model."""

    scaler: StandardScaler
    feature_names: list[str]
    data: pd.DataFrame
    x_test: pd.DataFrame
    y_test: pd.Series
    results: dict[str, ModelResult]
    best_model_name: str = field(default="")


@dataclass(frozen=True)
class PredictionResult:
    """Outcome of a single diagnostic prediction."""

    is_benign: bool
    confidence: float
    probability_benign: float
    probability_malignant: float
    model_used: str


# --------------------------------------------------------------------------
# Utility Functions
# --------------------------------------------------------------------------
def parse_bulk_values(raw_text: str) -> list[float]:
    """
    Parse a block of text containing numeric values separated by commas,
    semicolons, and/or newlines into a list of floats.

    Raises:
        ValueError: if any token cannot be converted to a float.
    """
    normalized = raw_text.replace("\n", ",").replace(";", ",")
    tokens = [token.strip() for token in normalized.split(",") if token.strip()]
    return [float(token) for token in tokens]


def validate_feature_count(values: list[float], expected: int = EXPECTED_FEATURE_COUNT) -> bool:
    """Return True if the number of parsed values matches what the model expects."""
    return len(values) == expected

def inject_custom_theme() -> None:
    """Inject a dark blue medical-dashboard CSS theme."""
    st.markdown(
        f"""
        <style>
        .stApp,
        [data-testid="stAppViewContainer"] {{
            background: #0b1220;
            color: #e2e8f0;
        }}

        [data-testid="stHeader"] {{
            background: #0b1220;
        }}

        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {PRIMARY_BLUE} 0%, {TEAL} 100%);
        }}

        section[data-testid="stSidebar"] * {{
            color: #f8fafc !important;
        }}

        h1, h2, h3, h4, p, li, label {{
            color: #e2e8f0 !important;
        }}

        div[data-testid="stMetric"] {{
            background-color: #111827;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
        }}

        .med-card {{
            background: #111827;
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
            margin-bottom: 0.75rem;
        }}

        .med-badge-benign {{
            display: inline-block;
            background: rgba(20, 184, 166, 0.15);
            color: #5eead4;
            border: 1px solid {TEAL};
            border-radius: 999px;
            padding: 4px 14px;
            font-weight: 600;
        }}

        .med-badge-malignant {{
            display: inline-block;
            background: rgba(239, 68, 68, 0.15);
            color: #fca5a5;
            border: 1px solid {MALIGNANT_COLOR};
            border-radius: 999px;
            padding: 4px 14px;
            font-weight: 600;
        }}

        .stTabs [data-baseweb="tab"] {{
            color: #cbd5e1;
            font-weight: 600;
        }}

        .stTabs [aria-selected="true"] {{
            color: #38bdf8 !important;
        }}

        input, textarea {{
            background-color: #1e293b !important;
            color: #f8fafc !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Data Loading & Model Training
# --------------------------------------------------------------------------
def _build_model_result(
    name: str,
    model: Any,
    x_test_scaled: pd.DataFrame,
    y_test: pd.Series,
) -> ModelResult:
    """Fit-independent step: compute every metric/curve for an already-fit model."""
    y_pred = model.predict(x_test_scaled)
    y_proba = model.predict_proba(x_test_scaled)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_proba)

    return ModelResult(
        name=name,
        model=model,
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision=float(precision_score(y_test, y_pred, zero_division=0)),
        recall=float(recall_score(y_test, y_pred, zero_division=0)),
        f1=float(f1_score(y_test, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, y_proba)),
        y_pred=y_pred,
        y_proba=y_proba,
        confusion=confusion_matrix(y_test, y_pred),
        fpr=fpr,
        tpr=tpr,
        pr_precision=pr_precision,
        pr_recall=pr_recall,
    )


@st.cache_resource(show_spinner=False)
def load_and_train_models() -> TrainedBundle:
    """
    Load the dataset, clean it, train every model in MODEL_FACTORY, and
    return a fully populated TrainedBundle with comparison metrics.

    Raises:
        FileNotFoundError: if the dataset is missing.
        RuntimeError: if training fails for any reason.
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find '{DATA_PATH}'. Please place the dataset in the "
            "same directory as this script."
        )

    try:
        df = pd.read_csv(DATA_PATH)
        df = df.drop(columns=DROPPED_COLUMNS, errors="ignore")

        if TARGET_COLUMN not in df.columns:
            raise RuntimeError(f"Expected a '{TARGET_COLUMN}' column in the dataset.")

        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(DIAGNOSIS_MAP)

        if df[TARGET_COLUMN].isna().any():
            raise RuntimeError(
                "Found diagnosis values other than 'M' or 'B'. Please clean the dataset."
            )

        features = df.drop(columns=TARGET_COLUMN)
        target = df[TARGET_COLUMN].astype(int)
        feature_names: list[str] = features.columns.tolist()

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=target,
        )

        scaler = StandardScaler()
        # Wrap scaled arrays back into DataFrames (with feature names) so that
        # every model is fit and later queried with consistent, named columns —
        # this avoids sklearn's "X does not have valid feature names" warnings.
        x_train_scaled = pd.DataFrame(
            scaler.fit_transform(x_train), columns=feature_names, index=x_train.index
        )
        x_test_scaled = pd.DataFrame(
            scaler.transform(x_test), columns=feature_names, index=x_test.index
        )

        results: dict[str, ModelResult] = {}
        for name, factory in MODEL_FACTORY.items():
            model = factory()
            model.fit(x_train_scaled, y_train)
            results[name] = _build_model_result(name, model, x_test_scaled, y_test)

        best_model_name = max(results, key=lambda key: results[key].roc_auc)

        return TrainedBundle(
            scaler=scaler,
            feature_names=feature_names,
            data=df,
            x_test=x_test_scaled.reset_index(drop=True),
            y_test=y_test.reset_index(drop=True),
            results=results,
            best_model_name=best_model_name,
        )

    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced to the user via st.error
        raise RuntimeError(f"Error during model training: {exc}") from exc


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def generate_prediction(
    bundle: TrainedBundle, feature_values: list[float], model_name: str
) -> PredictionResult:
    """
    Scale the given feature values and run them through the chosen model.

    Raises:
        ValueError: if feature_values does not have the expected length.
    """
    if not validate_feature_count(feature_values):
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} values, received {len(feature_values)}."
        )

    model = bundle.results[model_name].model
    input_df = pd.DataFrame([feature_values], columns=bundle.feature_names)
    scaled_input = pd.DataFrame(
        bundle.scaler.transform(input_df), columns=bundle.feature_names
    )

    prediction = int(model.predict(scaled_input)[0])
    probabilities = model.predict_proba(scaled_input)[0]
    probability_malignant = float(probabilities[0])
    probability_benign = float(probabilities[1])

    is_benign = prediction == 1
    confidence = probability_benign if is_benign else probability_malignant

    return PredictionResult(
        is_benign=is_benign,
        confidence=confidence,
        probability_benign=probability_benign,
        probability_malignant=probability_malignant,
        model_used=model_name,
    )


def predict_batch(
    bundle: TrainedBundle, batch_df: pd.DataFrame, model_name: str
) -> pd.DataFrame:
    """
    Run predictions for every row of a batch dataframe.

    Raises:
        ValueError: if required feature columns are missing.
    """
    missing = [col for col in bundle.feature_names if col not in batch_df.columns]
    if missing:
        raise ValueError(
            "The uploaded CSV is missing required columns: " + ", ".join(missing)
        )

    model = bundle.results[model_name].model
    ordered = batch_df[bundle.feature_names].apply(pd.to_numeric, errors="coerce")

    if ordered.isna().any().any():
        raise ValueError(
            "The uploaded CSV contains non-numeric or empty values in feature columns."
        )

    scaled = pd.DataFrame(bundle.scaler.transform(ordered), columns=bundle.feature_names)
    predictions = model.predict(scaled)
    probabilities = model.predict_proba(scaled)

    output = batch_df.copy()
    output["prediction"] = [DIAGNOSIS_LABELS[p] for p in predictions]
    output["confidence"] = [
        probabilities[i, 1] if predictions[i] == 1 else probabilities[i, 0]
        for i in range(len(predictions))
    ]
    output["probability_benign"] = probabilities[:, 1]
    output["probability_malignant"] = probabilities[:, 0]
    return output


# --------------------------------------------------------------------------
# Visualization — Dataset Explorer
# --------------------------------------------------------------------------
def build_feature_distribution_figure(data: pd.DataFrame, feature: str) -> go.Figure:
    """Build a histogram + box-plot overlay comparing a feature across diagnoses."""
    plot_df = data.copy()
    plot_df["Diagnosis"] = plot_df[TARGET_COLUMN].map(DIAGNOSIS_LABELS)
    fig = px.histogram(
        plot_df,
        x=feature,
        color="Diagnosis",
        color_discrete_map={"Malignant": MALIGNANT_COLOR, "Benign": BENIGN_COLOR},
        marginal="box",
        barmode="overlay",
        opacity=0.75,
    )
    fig.update_layout(title=f"Distribution of '{feature}' by Diagnosis")
    return fig


def build_correlation_heatmap(data: pd.DataFrame, feature_names: list[str]) -> go.Figure:
    """Build a correlation heatmap for the selected numeric features."""
    corr = data[feature_names].corr(method="pearson")

    fig = px.imshow(
        corr,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_layout(title="Feature Correlation Heatmap", height=650)
    return fig


def build_target_distribution_figure(data: pd.DataFrame) -> go.Figure:
    """Build a pie chart of the Malignant / Benign class balance."""
    counts = data[TARGET_COLUMN].map(DIAGNOSIS_LABELS).value_counts()
    fig = px.pie(
        names=counts.index,
        values=counts.values,
        color=counts.index,
        color_discrete_map={"Malignant": MALIGNANT_COLOR, "Benign": BENIGN_COLOR},
        hole=0.45,
    )
    fig.update_layout(title="Target Class Distribution")
    return fig


def build_box_plot_figure(data: pd.DataFrame, feature: str) -> go.Figure:
    """Build a box plot of a feature grouped by diagnosis, for outlier inspection."""
    plot_df = data.copy()
    plot_df["Diagnosis"] = plot_df[TARGET_COLUMN].map(DIAGNOSIS_LABELS)
    fig = px.box(
        plot_df,
        x="Diagnosis",
        y=feature,
        color="Diagnosis",
        color_discrete_map={"Malignant": MALIGNANT_COLOR, "Benign": BENIGN_COLOR},
        points="outliers",
    )
    fig.update_layout(title=f"Outlier View — '{feature}'")
    return fig


def count_outliers_iqr(series: pd.Series) -> int:
    """Count values outside 1.5x IQR — a simple, fast outlier heuristic."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


# --------------------------------------------------------------------------
# Visualization — Model Comparison & Explainability
# --------------------------------------------------------------------------
def build_model_comparison_table(results: dict[str, ModelResult]) -> pd.DataFrame:
    """Build a sortable comparison table across all trained models."""
    rows = [
        {
            "Model": r.name,
            "Accuracy": r.accuracy,
            "Precision": r.precision,
            "Recall": r.recall,
            "F1-Score": r.f1,
            "ROC AUC": r.roc_auc,
        }
        for r in results.values()
    ]
    return pd.DataFrame(rows).sort_values("ROC AUC", ascending=False).reset_index(drop=True)


def build_roc_curve_figure(results: dict[str, ModelResult], highlight: str) -> go.Figure:
    """Build an overlaid ROC curve for every trained model."""
    fig = go.Figure()
    for name, result in results.items():
        width = 4 if name == highlight else 1.5
        fig.add_trace(
            go.Scatter(
                x=result.fpr,
                y=result.tpr,
                mode="lines",
                name=f"{name} (AUC={result.roc_auc:.3f})",
                line=dict(width=width),
            )
        )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline",
                    line=dict(dash="dash", color="gray"))
    )
    fig.update_layout(
        title="ROC Curves — All Models",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=500,
    )
    return fig


def build_precision_recall_figure(results: dict[str, ModelResult], highlight: str) -> go.Figure:
    """Build an overlaid Precision-Recall curve for every trained model."""
    fig = go.Figure()
    for name, result in results.items():
        width = 4 if name == highlight else 1.5
        fig.add_trace(
            go.Scatter(
                x=result.pr_recall,
                y=result.pr_precision,
                mode="lines",
                name=name,
                line=dict(width=width),
            )
        )
    fig.update_layout(
        title="Precision-Recall Curves — All Models",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=500,
    )
    return fig


def build_confusion_matrix_figure(result: ModelResult) -> go.Figure:
    """Build an annotated confusion matrix heatmap for one model."""
    labels = ["Malignant", "Benign"]
    fig = px.imshow(
        result.confusion,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    fig.update_layout(title=f"Confusion Matrix — {result.name}", height=430)
    return fig


def build_feature_importance_figure(
    feature_names: list[str], importances: np.ndarray, title: str, top_n: int = TOP_N_FEATURES
) -> go.Figure:
    """Build a horizontal bar chart of the top-N most important features."""
    importance_df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=True)

    fig = px.bar(
        importance_df.tail(top_n),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Teal",
        title=title,
    )
    fig.update_layout(yaxis_title="", xaxis_title="Relative Importance")
    return fig


@st.cache_data(show_spinner=False)
def compute_permutation_importance(
    _model: Any, x_test: pd.DataFrame, y_test: pd.Series, feature_names: tuple[str, ...]
) -> np.ndarray:
    """Compute permutation importance — works for any model, tree-based or not."""
    result = permutation_importance(
        _model, x_test, y_test, n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1
    )
    return getattr(result, "importances_mean")


def build_risk_gauge_figure(probability_malignant: float) -> go.Figure:
    """Build a gauge chart visualizing malignancy risk (0-100%)."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_malignant * 100,
            number={"suffix": "%"},
            title={"text": "Malignancy Risk"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": SLATE},
                "steps": [
                    {"range": [0, 30], "color": "rgba(20, 184, 166, 0.25)"},
                    {"range": [30, 70], "color": "rgba(234, 179, 8, 0.25)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": MALIGNANT_COLOR, "width": 4},
                    "thickness": 0.8,
                    "value": probability_malignant * 100,
                },
            },
        )
    )
    fig.update_layout(height=320, margin=dict(t=60, b=10, l=30, r=30))
    return fig


# --------------------------------------------------------------------------
# Report Generation
# --------------------------------------------------------------------------
def build_report_dict(
    feature_names: list[str], feature_values: list[float], result: PredictionResult
) -> dict:
    """Assemble a JSON-serializable report of a single prediction."""
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_used": result.model_used,
        "diagnosis": "Benign" if result.is_benign else "Malignant",
        "confidence": round(result.confidence, 4),
        "probability_benign": round(result.probability_benign, 4),
        "probability_malignant": round(result.probability_malignant, 4),
        "recommendation": (
            "Findings are consistent with a benign mass. Routine follow-up screening "
            "is still recommended per standard guidelines."
            if result.is_benign
            else "Findings suggest malignant characteristics. Prompt consultation with "
            "an oncologist or breast specialist is strongly recommended."
        ),
        "disclaimer": (
            "This is an AI decision-support output, not a medical diagnosis. "
            "Always consult a qualified healthcare professional."
        ),
        "patient_inputs": dict(zip(feature_names, feature_values)),
    }


def build_pdf_report(report: dict) -> bytes:
    """Render a single-prediction report dict as a simple PDF (bytes)."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Breast Cancer Diagnostic Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated: {report['timestamp']}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, f"Diagnosis: {report['diagnosis']}", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"Model used: {report['model_used']}", ln=True)
    pdf.cell(0, 7, f"Confidence: {report['confidence']:.2%}", ln=True)
    pdf.cell(0, 7, f"P(Benign): {report['probability_benign']:.2%}", ln=True)
    pdf.cell(0, 7, f"P(Malignant): {report['probability_malignant']:.2%}", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Recommendation", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, report["recommendation"])
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Patient Input Values", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for name, value in report["patient_inputs"].items():
        pdf.cell(0, 5.5, f"{name}: {value:.4f}", ln=True)

    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 5, report["disclaimer"])

    return bytes(pdf.output(dest="S"))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
def render_sidebar(bundle: TrainedBundle) -> str:
    """Render the sidebar with model selection, metrics, and a legend. Returns the active model name."""
    st.sidebar.title(f"{PAGE_ICON} Control Panel")
    st.sidebar.caption("AI Healthcare Decision Support")
    st.sidebar.divider()

    model_names = list(bundle.results.keys())
    default_index = model_names.index(bundle.best_model_name)
    active_model = st.sidebar.selectbox(
        "Active Prediction Model",
        options=model_names,
        index=default_index,
        help="The model used for the Prediction Tool and Batch Prediction tabs.",
    )
    if active_model == bundle.best_model_name:
        st.sidebar.success(f"⭐ Best performer (by ROC AUC)")

    active_result = bundle.results[active_model]
    st.sidebar.metric("Accuracy", f"{active_result.accuracy:.1%}")
    st.sidebar.metric("ROC AUC", f"{active_result.roc_auc:.3f}")
    st.sidebar.metric("F1-Score", f"{active_result.f1:.1%}")

    st.sidebar.divider()
    st.sidebar.markdown("**Legend**")
    st.sidebar.markdown(
        "- 🔴 **Malignant** — Cancerous\n"
        "- 🟢 **Benign** — Non-cancerous"
    )
    st.sidebar.divider()
    st.sidebar.caption(
        f"{len(bundle.results)} models trained · {len(bundle.feature_names)} input features · "
        f"{len(bundle.data)} patient records"
    )
    return active_model


# --------------------------------------------------------------------------
# Main UI — Prediction Tool Tab
# --------------------------------------------------------------------------
def render_manual_entry(bundle: TrainedBundle) -> list[float]:
    """Render per-feature number inputs, pre-filled with dataset averages."""
    if st.button("↺ Reset to Dataset Averages", width="content"):
        for feature in bundle.feature_names:
            st.session_state.pop(f"manual_input_{feature}", None)
        st.rerun()

    values: list[float] = []
    columns = st.columns(3)

    for index, feature in enumerate(bundle.feature_names):
        target_column = columns[index % 3]
        default_value = float(bundle.data[feature].mean())
        value = target_column.number_input(
            label=feature,
            value=default_value,
            format="%.4f",
            key=f"manual_input_{feature}",
        )
        values.append(float(value))

    return values


def render_bulk_entry() -> list[float]:
    """Render a text area for pasting comma/newline/semicolon separated values."""
    st.info(f"Paste {EXPECTED_FEATURE_COUNT} values separated by commas, semicolons, or newlines.")
    bulk_text = st.text_area(
        "Paste values here:",
        height=150,
        placeholder="17.99, 10.38, 122.8, 1001.0, 0.1184, ...",
    )

    if not bulk_text.strip():
        return []

    try:
        parsed_values = parse_bulk_values(bulk_text)
    except ValueError:
        st.error("❌ Invalid characters found. Please ensure you only paste numbers.")
        return []

    if not validate_feature_count(parsed_values):
        st.warning(
            f"⚠️ Input contains {len(parsed_values)} values, "
            f"but the model needs exactly {EXPECTED_FEATURE_COUNT}."
        )

    return parsed_values


def render_prediction_result(
    bundle: TrainedBundle, feature_values: list[float], model_name: str
) -> None:
    """Run a prediction, render the styled result panel, log history, and offer exports."""
    if not validate_feature_count(feature_values):
        st.error(
            f"Cannot predict: please provide exactly {EXPECTED_FEATURE_COUNT} "
            "numerical values."
        )
        return

    try:
        result = generate_prediction(bundle, feature_values, model_name)
    except ValueError as exc:
        st.error(f"❌ {exc}")
        return

    badge_class = "med-badge-benign" if result.is_benign else "med-badge-malignant"
    badge_text = "✅ Benign" if result.is_benign else "🚨 Malignant"
    st.markdown(f'<span class="{badge_class}">{badge_text}</span>', unsafe_allow_html=True)
    st.write("")
    st.write(f"Confidence Level: **{result.confidence:.2%}**  ·  Model: **{model_name}**")

    gauge_col, info_col = st.columns([1, 1])
    with gauge_col:
        st.plotly_chart(
            build_risk_gauge_figure(result.probability_malignant),
            width="stretch",
        )
    with info_col:
        st.metric("P(Benign)", f"{result.probability_benign:.1%}")
        st.metric("P(Malignant)", f"{result.probability_malignant:.1%}")

    if result.is_benign:
        st.info(
            "**Recommendation:** Findings are consistent with a benign mass. "
            "Routine follow-up screening is still recommended per standard guidelines."
        )
    else:
        st.warning(
            "**Recommendation:** Findings suggest malignant characteristics. "
            "Prompt consultation with an oncologist or breast specialist is strongly recommended."
        )
    st.caption(
        "This prediction is generated by a machine-learning model and is intended as a "
        "decision-support aid only. Always consult a qualified medical professional for "
        "an official diagnosis."
    )

    # Log to session history
    history_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "diagnosis": "Benign" if result.is_benign else "Malignant",
        "confidence": round(result.confidence, 4),
        "probability_benign": round(result.probability_benign, 4),
        "probability_malignant": round(result.probability_malignant, 4),
    }
    st.session_state.setdefault(HISTORY_KEY, [])
    st.session_state[HISTORY_KEY].insert(0, history_entry)

    # Exports
    report = build_report_dict(bundle.feature_names, feature_values, result)
    st.markdown("##### Export This Result")
    export_cols = st.columns(3)
    with export_cols[0]:
        st.download_button(
            "⬇️ JSON Report",
            data=json.dumps(report, indent=2),
            file_name="prediction_report.json",
            mime="application/json",
            width="stretch",
        )
    with export_cols[1]:
        csv_buffer = io.StringIO()
        pd.DataFrame([report["patient_inputs"]]).assign(
            diagnosis=report["diagnosis"], confidence=report["confidence"]
        ).to_csv(csv_buffer, index=False)
        st.download_button(
            "⬇️ CSV Report",
            data=csv_buffer.getvalue(),
            file_name="prediction_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with export_cols[2]:
        if PDF_AVAILABLE:
            st.download_button(
                "⬇️ PDF Report",
                data=build_pdf_report(report),
                file_name="prediction_report.pdf",
                mime="application/pdf",
                width="stretch",
            )
        else:
            st.caption("PDF export unavailable (install `fpdf2`).")


def render_prediction_tab(bundle: TrainedBundle, model_name: str) -> None:
    """Render the full 'Prediction Tool' tab."""
    st.subheader("Patient Diagnostic Input")

    col_input, col_result = st.columns([1.2, 1], gap="large")

    with col_input:
        input_mode = st.radio(
            "Select Input Method:",
            options=["Individual Sliders", "Bulk CSV Paste"],
            horizontal=True,
        )

        if input_mode == "Bulk CSV Paste":
            feature_values = render_bulk_entry()
        else:
            feature_values = render_manual_entry(bundle)

    with col_result:
        st.markdown("### Diagnosis Result")
        if st.button(
            "Generate Diagnostic Prediction",
            type="primary",
            width="stretch",
        ):
            with st.spinner("Running inference..."):
                render_prediction_result(bundle, feature_values, model_name)


# --------------------------------------------------------------------------
# Main UI — Batch Prediction Tab
# --------------------------------------------------------------------------
def render_batch_tab(bundle: TrainedBundle, model_name: str) -> None:
    """Render the full 'Batch Prediction' tab."""
    st.subheader("Batch CSV Prediction")
    st.write(
        f"Upload a CSV containing the {EXPECTED_FEATURE_COUNT} feature columns "
        "(same names as the training dataset). Extra columns like `id` are ignored."
    )

    uploaded_file = st.file_uploader("Upload patient batch CSV", type=["csv"])
    if uploaded_file is None:
        return

    try:
        batch_df = pd.read_csv(uploaded_file)
    except Exception:
        st.error("❌ Could not read the uploaded file. Please upload a valid CSV.")
        return

    if batch_df.empty:
        st.error("❌ The uploaded CSV is empty.")
        return

    try:
        with st.spinner("Scoring batch..."):
            scored = predict_batch(bundle, batch_df, model_name)
    except ValueError as exc:
        st.error(f"❌ {exc}")
        return

    malignant_count = int((scored["prediction"] == "Malignant").sum())
    benign_count = int((scored["prediction"] == "Benign").sum())

    metric_cols = st.columns(3)
    metric_cols[0].metric("Total Records", len(scored))
    metric_cols[1].metric("🔴 Malignant", malignant_count)
    metric_cols[2].metric("🟢 Benign", benign_count)

    st.dataframe(
        scored[["prediction", "confidence", "probability_benign", "probability_malignant"]],
        width="stretch",
    )

    csv_out = scored.to_csv(index=False)
    st.download_button(
        "⬇️ Download Full Results CSV",
        data=csv_out,
        file_name="batch_predictions.csv",
        mime="text/csv",
    )


# --------------------------------------------------------------------------
# Main UI — Dataset Explorer Tab
# --------------------------------------------------------------------------
def render_explorer_tab(bundle: TrainedBundle) -> None:
    """Render the full 'Dataset Explorer' tab."""
    st.subheader("Explore the Data")

    overview_cols = st.columns(4)
    overview_cols[0].metric("Records", len(bundle.data))
    overview_cols[1].metric("Features", len(bundle.feature_names))
    overview_cols[2].metric("Missing Values", int(bundle.data.isna().sum().sum()))
    overview_cols[3].metric("Duplicate Rows", int(bundle.data.duplicated().sum()))

    with st.expander("📄 Dataset Preview", expanded=True):
        st.dataframe(bundle.data.head(20), width="stretch")

    with st.expander("📊 Summary Statistics"):
        st.dataframe(bundle.data.describe().T, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(build_target_distribution_figure(bundle.data), width="stretch")
    with col_b:
        selected_feature = st.selectbox(
            "Select Feature to Examine:", bundle.feature_names, key="explorer_feature"
        )
        st.plotly_chart(
            build_feature_distribution_figure(bundle.data, selected_feature),
            width="stretch",
        )

    box_col, outlier_col = st.columns([2, 1])
    with box_col:
        st.plotly_chart(build_box_plot_figure(bundle.data, selected_feature), width="stretch")
    with outlier_col:
        st.markdown("##### Outlier Counts (IQR method)")
        outlier_counts = pd.DataFrame(
            {
                "Feature": bundle.feature_names,
                "Outliers": [count_outliers_iqr(bundle.data[f]) for f in bundle.feature_names],
            }
        ).sort_values("Outliers", ascending=False)
        st.dataframe(outlier_counts, width="stretch", height=430)

    st.markdown("##### Correlation Heatmap")
    default_corr_features = bundle.feature_names[:12]
    corr_features = st.multiselect(
        "Features to include in the heatmap:",
        options=bundle.feature_names,
        default=default_corr_features,
    )
    if corr_features:
        st.plotly_chart(
            build_correlation_heatmap(bundle.data, corr_features), width="stretch"
        )
    else:
        st.info("Select at least one feature to render the heatmap.")


# --------------------------------------------------------------------------
# Main UI — Model Comparison Tab
# --------------------------------------------------------------------------
def render_model_comparison_tab(bundle: TrainedBundle, model_name: str) -> None:
    """Render the full 'Model Comparison' tab."""
    st.subheader("Model Performance Comparison")
    st.caption(f"⭐ Best model by ROC AUC: **{bundle.best_model_name}**")

    comparison_df = build_model_comparison_table(bundle.results)
    st.dataframe(
        comparison_df.style.format(
            {c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"]}
        ),
        width="stretch",
    )

    curve_col1, curve_col2 = st.columns(2)
    with curve_col1:
        st.plotly_chart(
            build_roc_curve_figure(bundle.results, model_name), width="stretch"
        )
    with curve_col2:
        st.plotly_chart(
            build_precision_recall_figure(bundle.results, model_name), width="stretch"
        )

    st.plotly_chart(
        build_confusion_matrix_figure(bundle.results[model_name]), width="stretch"
    )


# --------------------------------------------------------------------------
# Main UI — Explainability Tab
# --------------------------------------------------------------------------
def render_explainability_tab(bundle: TrainedBundle, model_name: str) -> None:
    """Render the full 'Explainability' tab."""
    st.subheader("Model Interpretation")
    result = bundle.results[model_name]

    if hasattr(result.model, "feature_importances_"):
        st.write(f"Native feature importances for **{model_name}**:")
        figure = build_feature_importance_figure(
            bundle.feature_names,
            getattr(result.model, "feature_importances_"),
            title=f"Top {TOP_N_FEATURES} Features — {model_name}",
        )
        st.plotly_chart(figure, width="stretch")
    else:
        st.write(
            f"**{model_name}** has no built-in feature importances, so permutation "
            "importance is shown instead (how much accuracy drops when a feature is shuffled)."
        )
        with st.spinner("Computing permutation importance..."):
            importances = compute_permutation_importance(
                result.model, bundle.x_test, bundle.y_test, tuple(bundle.feature_names)
            )
        figure = build_feature_importance_figure(
            bundle.feature_names,
            importances,
            title=f"Permutation Importance — {model_name}",
        )
        st.plotly_chart(figure, width="stretch")

    top_features = (
        pd.Series(
            getattr(result.model, "feature_importances_")
            if hasattr(result.model, "feature_importances_")
            else compute_permutation_importance(
                result.model, bundle.x_test, bundle.y_test, tuple(bundle.feature_names)
            ),
            index=bundle.feature_names,
        )
        .sort_values(ascending=False)
        .head(5)
    )
    st.markdown("##### Top Contributing Features")
    st.write(
        "The features with the strongest influence on this model's decisions are: "
        + ", ".join(f"**{name}**" for name in top_features.index) + "."
    )


# --------------------------------------------------------------------------
# Main UI — Prediction History Tab
# --------------------------------------------------------------------------
def render_history_tab() -> None:
    """Render the full 'Prediction History' tab."""
    st.subheader("Recent Predictions")
    history = st.session_state.get(HISTORY_KEY, [])

    if not history:
        st.info("No predictions yet this session. Run one from the Prediction Tool tab.")
        return

    history_df = pd.DataFrame(history)
    st.dataframe(history_df, width="stretch")

    button_cols = st.columns(2)
    with button_cols[0]:
        st.download_button(
            "⬇️ Export History as CSV",
            data=history_df.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv",
        )
    with button_cols[1]:
        if st.button("🗑️ Clear History"):
            st.session_state[HISTORY_KEY] = []
            st.rerun()


# --------------------------------------------------------------------------
# Main UI — Medical Information Tab
# --------------------------------------------------------------------------
def render_medical_info_tab() -> None:
    """Render the full 'Medical Information' educational tab."""
    st.subheader("About Breast Cancer")
    st.markdown(
        """
        Breast cancer occurs when cells in breast tissue grow uncontrollably, and it
        remains one of the most common cancers affecting women worldwide, though it
        can also occur in men. Early detection through screening substantially
        improves treatment outcomes.
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### Common Risk Factors")
        st.markdown(
            "- Increasing age\n"
            "- Family history / inherited gene mutations\n"
            "- Early menstruation or late menopause\n"
            "- Dense breast tissue\n"
            "- Radiation exposure history\n"
            "- Obesity and lack of physical activity\n"
            "- Alcohol consumption"
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### Prevention & Screening")
        st.markdown(
            "- Regular mammograms as recommended by a physician\n"
            "- Routine clinical breast exams\n"
            "- Maintaining a healthy weight and active lifestyle\n"
            "- Limiting alcohol intake\n"
            "- Genetic counseling for high-risk individuals"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### Common Symptoms")
        st.markdown(
            "- A new lump or thickening in the breast or underarm\n"
            "- Change in breast size, shape, or contour\n"
            "- Skin dimpling or puckering\n"
            "- Nipple discharge or inversion\n"
            "- Persistent breast or nipple pain"
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown("#### When to Consult a Doctor")
        st.markdown(
            "Seek prompt medical evaluation for any new or persistent breast changes, "
            "regardless of age or perceived risk. Early detection is one of the "
            "strongest predictors of successful treatment."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.error(
        "**Medical Disclaimer:** This application is an educational and "
        "decision-support demonstration only. It is **not** a certified medical "
        "device and must **not** be used as a substitute for professional medical "
        "diagnosis, advice, or treatment. Always consult a qualified healthcare "
        "provider with any questions regarding a medical condition."
    )


# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
def render_footer() -> None:
    """Render the page footer."""
    st.divider()
    st.caption(
        "Developed for Breast Cancer Prediction Research · "
        "Dataset: Wisconsin Diagnostic Breast Cancer (WDBC) · "
        "For educational and portfolio demonstration purposes only."
    )


# --------------------------------------------------------------------------
# Application Entry Point
# --------------------------------------------------------------------------
def main() -> None:
    """Configure the page, load the models, and render the full dashboard."""
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
    inject_custom_theme()

    try:
        with st.spinner("Loading dataset and training models..."):
            bundle = load_and_train_models()
    except FileNotFoundError as exc:
        st.error("### 🚨 File Not Found!")
        st.write(str(exc))
        st.info(f"Current Directory: {os.getcwd()}")
        st.stop()
        return
    except RuntimeError as exc:
        st.error(f"### 🚨 Training Failed\n{exc}")
        st.stop()
        return

    active_model = render_sidebar(bundle)

    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.markdown(
        "A decision-support tool for analyzing tumor characteristics and predicting "
        "malignancy based on the Wisconsin Breast Cancer Dataset."
    )

    (
        tab_prediction,
        tab_batch,
        tab_explorer,
        tab_comparison,
        tab_explain,
        tab_history,
        tab_medical,
    ) = st.tabs(
        [
            "🔍 Prediction Tool",
            "📁 Batch Prediction",
            "📊 Dataset Explorer",
            "🏆 Model Comparison",
            "🧠 Explainability",
            "🕒 History",
            "❤️ Medical Info",
        ]
    )

    with tab_prediction:
        render_prediction_tab(bundle, active_model)

    with tab_batch:
        render_batch_tab(bundle, active_model)

    with tab_explorer:
        render_explorer_tab(bundle)

    with tab_comparison:
        render_model_comparison_tab(bundle, active_model)

    with tab_explain:
        render_explainability_tab(bundle, active_model)

    with tab_history:
        render_history_tab()

    with tab_medical:
        render_medical_info_tab()

    render_footer()


if __name__ == "__main__":
    main()
