"""Streamlit front end for the churn model.

Run:  streamlit run app/streamlit_app.py
Set CHURN_API_URL (e.g. http://localhost:8000) to send requests to the FastAPI
service instead of loading the model in this process.
"""

from __future__ import annotations

import json
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

from churn import config
from churn.data import normalize_features
from churn.predict import ModelNotFoundError, load_bundle, predict_frame, predict_one

API_URL = os.getenv("CHURN_API_URL", "").rstrip("/")

RISK_COLORS = {"high": "#B42318", "medium": "#B54708", "low": "#067647"}
UP, DOWN, ACCENT, INK = "#B42318", "#0F766E", "#0F766E", "#1C1917"

st.set_page_config(page_title="Churn Risk", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1200px;}
      .pill {display:inline-block; padding:2px 12px; border-radius:999px; color:#fff;
             font-weight:600; font-size:0.85rem; letter-spacing:0.01em;}
      .big-number {font-size:3.2rem; font-weight:700; line-height:1; margin:0.2rem 0 0.4rem;}
      .muted {color:#78716C;}
      div[data-testid="stMetricValue"] {font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- model access (local or through the API) ----------

@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_bundle()


def score_one(record: dict) -> dict:
    if API_URL:
        r = requests.post(f"{API_URL}/predict", json=record, timeout=30)
        r.raise_for_status()
        return r.json()
    return predict_one(record, bundle=get_bundle())


def score_many(df: pd.DataFrame) -> pd.DataFrame:
    if API_URL:
        # Raw files store SeniorCitizen as 0/1 and blank TotalCharges; the API expects clean values.
        records = json.loads(normalize_features(df[config.INPUT_FEATURES]).to_json(orient="records"))
        r = requests.post(f"{API_URL}/predict/batch", json={"customers": records}, timeout=120)
        r.raise_for_status()
        return pd.DataFrame(r.json()["predictions"])
    return predict_frame(df, bundle=get_bundle())


def model_info() -> dict:
    if API_URL:
        health = requests.get(f"{API_URL}/health", timeout=10).json()
        metrics = requests.get(f"{API_URL}/model/metrics", timeout=10).json()
        return {"model_name": health["model"], "threshold": health["threshold"], "metrics": metrics}
    return get_bundle()


# ---------- page 1: one customer ----------

PRESETS = {
    "New fiber customer, monthly contract": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 95.7,
    },
    "Five-year customer, two-year contract": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "Yes",
        "tenure": 62, "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
        "PaperlessBilling": "No", "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 74.4,
    },
}

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
ADDON_LABELS = {
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
}
PAYMENT_METHODS = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]


def _select(label, options, preset, field, key_prefix, col):
    return col.selectbox(label, options, index=options.index(preset[field]), key=f"{key_prefix}{field}")


def customer_form() -> dict | None:
    start = st.radio("Start from", list(PRESETS), horizontal=True)
    p = PRESETS[start]
    k = f"{start}-"

    with st.form("customer"):
        a, s, d = st.columns(3, gap="large")
        a.markdown("**Account**")
        tenure = a.slider("Months as a customer", 0, 72, p["tenure"], key=k + "tenure")
        contract = _select("Contract", ["Month-to-month", "One year", "Two year"], p, "Contract", k, a)
        payment = _select("Payment method", PAYMENT_METHODS, p, "PaymentMethod", k, a)
        paperless = _select("Paperless billing", ["Yes", "No"], p, "PaperlessBilling", k, a)
        monthly = a.number_input("Monthly charges ($)", 0.0, 200.0, p["MonthlyCharges"], 0.5, key=k + "mc")

        s.markdown("**Services**")
        phone = _select("Phone service", ["Yes", "No"], p, "PhoneService", k, s)
        lines = _select("Multiple lines", ["Yes", "No"],
                        {**p, "MultipleLines": p["MultipleLines"] if p["MultipleLines"] != "No phone service"
                         else "No"}, "MultipleLines", k, s)
        internet = _select("Internet service", ["Fiber optic", "DSL", "No"], p, "InternetService", k, s)
        addons = s.multiselect(
            "Add-ons", ADDONS, default=[c for c in ADDONS if p[c] == "Yes"],
            format_func=ADDON_LABELS.get, key=k + "addons",
        )

        d.markdown("**Profile**")
        gender = _select("Gender", ["Female", "Male"], p, "gender", k, d)
        senior = _select("Senior citizen", ["No", "Yes"], p, "SeniorCitizen", k, d)
        partner = _select("Has a partner", ["No", "Yes"], p, "Partner", k, d)
        dependents = _select("Has dependents", ["No", "Yes"], p, "Dependents", k, d)

        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if not submitted:
        return None

    record = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone,
        "MultipleLines": "No phone service" if phone == "No" else lines,
        "InternetService": internet, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        # Total billed so far; the dataset stores 0 for customers in their first month.
        "TotalCharges": round(monthly * tenure, 2),
    }
    for c in ADDONS:
        record[c] = "No internet service" if internet == "No" else ("Yes" if c in addons else "No")
    return record


def factor_chart(factors: list[dict]) -> alt.Chart:
    df = pd.DataFrame(factors)
    df["shown"] = df["label"] + " = " + df["value"].astype(str)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("impact:Q", title="Effect on churn score (SHAP)"),
            y=alt.Y(
                "shown:N",
                sort=alt.EncodingSortField("impact", op="sum", order="descending"),
                title=None,
                axis=alt.Axis(labelLimit=320, labelFontSize=13, labelOverlap=False),
            ),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"],
                            range=[UP, DOWN]), legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["label", "value", alt.Tooltip("impact:Q", format=".3f"), "direction"],
        )
        .properties(height=alt.Step(40))
    )


def page_score_customer():
    st.title("Churn risk for one customer")
    st.markdown(
        '<p class="muted">Enter a customer\'s account and services. The model returns the chance they '
        "cancel, the five details that moved the score most, and what a retention team could offer.</p>",
        unsafe_allow_html=True,
    )
    record = customer_form()
    if record is None:
        return

    try:
        res = score_one(record)
    except (ModelNotFoundError, requests.RequestException) as exc:
        st.error(f"Could not score the customer: {exc}")
        return

    st.divider()
    left, right = st.columns([2, 3], gap="large")
    color = RISK_COLORS[res["risk_level"]]
    with left:
        st.markdown("**Chance this customer cancels**")
        st.markdown(f'<div class="big-number" style="color:{color}">{res["churn_probability"]:.0%}</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<span class="pill" style="background:{color}">{res["risk_level"].title()} risk</span>',
                    unsafe_allow_html=True)
        verdict = "Flag for the retention team." if res["will_churn"] else "No action needed now."
        st.write("")
        st.write(f"Decision threshold is {res['threshold']:.0%}. {verdict}")
        st.caption(f"Model: {res['model']}")
    with right:
        st.markdown("**Why the model says this**")
        st.altair_chart(factor_chart(res["top_factors"]), use_container_width=True)

    if res.get("recommendations"):
        st.markdown("**Suggested retention actions**")
        for tip in res["recommendations"]:
            st.markdown(f"- {tip}")


# ---------- page 2: a file of customers ----------

def page_score_file():
    st.title("Score a customer file")
    st.markdown(
        '<p class="muted">Upload a CSV with the dataset\'s columns. Every row gets a churn probability '
        "and a risk band; download the scored file to hand to the retention team.</p>",
        unsafe_allow_html=True,
    )
    up_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")
    upload = up_col.file_uploader("Customer CSV", type="csv")
    use_sample = sample_col.button("Use the 200-customer sample", use_container_width=True)

    if upload is not None:
        df = pd.read_csv(upload)
    elif use_sample or st.session_state.get("sample_loaded"):
        st.session_state["sample_loaded"] = True
        df = pd.read_csv(config.SAMPLE_DATA_PATH)
    else:
        with st.expander("Required columns"):
            st.code(", ".join(config.INPUT_FEATURES))
        return

    missing = [c for c in config.INPUT_FEATURES if c not in df.columns]
    if missing:
        st.error(f"The file is missing these columns: {', '.join(missing)}")
        return

    try:
        scored = score_many(df)
    except (ModelNotFoundError, requests.RequestException, ValueError) as exc:
        st.error(f"Could not score the file: {exc}")
        return

    out = pd.concat([df.reset_index(drop=True), scored], axis=1)
    threshold = float(model_info()["threshold"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers", f"{len(out):,}")
    m2.metric("Flagged to contact", f"{int(out['will_churn'].sum()):,}")
    m3.metric("High risk", f"{int((out['risk_level'] == 'high').sum()):,}")
    m4.metric("Average churn probability", f"{out['churn_probability'].mean():.0%}")

    if "Churn" in out:
        actual = out["Churn"].astype(str).isin(["Yes", "1"])
        if actual.any():
            caught = (actual & out["will_churn"]).sum() / actual.sum()
            st.caption(f"This file has known outcomes: {int(actual.sum())} of the {len(out)} customers "
                       f"left, and the model flagged {caught:.0%} of them.")

    hist = (
        alt.Chart(out)
        .mark_bar(color=ACCENT, opacity=0.85)
        .encode(x=alt.X("churn_probability:Q", bin=alt.Bin(step=0.05), title="Churn probability"),
                y=alt.Y("count():Q", title="Customers"))
    )
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="t:Q")
    st.altair_chart((hist + rule).properties(height=220), use_container_width=True)

    shown = ["customerID"] if "customerID" in out else []
    shown += ["churn_probability", "risk_level", "will_churn", "tenure", "Contract", "MonthlyCharges",
              "InternetService", "PaymentMethod"]
    st.dataframe(
        out.sort_values("churn_probability", ascending=False)[shown],
        use_container_width=True,
        hide_index=True,
        height=380,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", min_value=0.0, max_value=1.0, format="percent"),
            "risk_level": "Risk", "will_churn": "Flagged", "customerID": "Customer",
            "tenure": "Months", "MonthlyCharges": st.column_config.NumberColumn("Monthly $", format="%.2f"),
            "InternetService": "Internet", "PaymentMethod": "Payment",
        },
    )
    st.download_button(
        "Download scored CSV", out.to_csv(index=False).encode(), "scored_customers.csv", "text/csv",
        type="primary",
    )


# ---------- page 3: model report ----------

def page_model_report():
    info = model_info()
    m = info["metrics"]
    st.title("Model report")
    st.markdown(
        f'<p class="muted">Trained on {m["dataset"]["rows"]:,} telecom customers '
        f'({m["dataset"]["churn_rate"]:.1%} of them left). Three models were compared with '
        f"{config.CV_FOLDS}-fold cross-validation. The app uses {m['best_model']}: the simplest model whose "
        f"score is within one standard deviation of the top one. It was scored once on a held-out test set "
        f'of {m["dataset"]["test_rows"]:,} customers.</p>',
        unsafe_allow_html=True,
    )
    t = m["test_tuned_threshold"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC (test)", f"{t['roc_auc']:.3f}")
    c2.metric("Recall", f"{t['recall']:.0%}", help="Share of leaving customers the model catches")
    c3.metric("Precision", f"{t['precision']:.0%}", help="Share of flagged customers who really leave")
    c4.metric("Decision threshold", f"{m['threshold']:.2f}")

    st.markdown(
        f"The threshold was tuned on cross-validation predictions to maximise the F2 score, which weighs "
        f"recall twice as much as precision: missing a customer who leaves costs more than a retention "
        f"offer sent to one who would have stayed. At 0.50 the model would catch "
        f"{m['test_default_threshold']['recall']:.0%} of leavers; at {m['threshold']:.2f} it catches "
        f"{t['recall']:.0%}."
    )

    cv = pd.DataFrame(m["cv_results"]).rename(columns={
        "model": "Model", "cv_roc_auc_mean": "CV ROC-AUC", "cv_roc_auc_std": "Std"})
    cv["Test ROC-AUC"] = cv["Model"].map(m["test_roc_auc_all_models"])
    st.dataframe(cv, hide_index=True, use_container_width=True)

    images = [
        ("roc_curves.png", "feature_importance.png"),
        ("confusion_matrix.png", "threshold.png"),
    ]
    for row in images:
        cols = st.columns(2, gap="large")
        for col, name in zip(cols, row, strict=True):
            path = config.IMAGES_DIR / name
            if path.exists():
                col.image(str(path), use_container_width=True)


# ---------- navigation ----------

def main():
    try:
        info = model_info()
    except ModelNotFoundError:
        st.error("No trained model found. Run `python -m churn.train` first.")
        st.stop()
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API_URL}: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown("### Churn Risk")
        st.caption("Predicts which telecom customers are about to cancel, and why.")
        st.markdown(f"**Model** {info['model_name']}  \n**Threshold** {float(info['threshold']):.2f}")
        st.caption("Serving through the API" if API_URL else "Model loaded in this app")

    nav = st.navigation([
        st.Page(page_score_customer, title="Score a customer", url_path="customer", default=True),
        st.Page(page_score_file, title="Score a file", url_path="file"),
        st.Page(page_model_report, title="Model report", url_path="report"),
    ])
    nav.run()


main()
