from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# CardioAI | Explainable Heart Disease Prediction Demo
# Existing model compatibility: KNN + saved StandardScaler
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_heart_model.pkl"
SCALER_PATH = BASE_DIR / "heart_scaler.pkl"
COLUMNS_PATH = BASE_DIR / "heart_columns.pkl"
DATA_PATH = BASE_DIR / "heart.csv"

st.set_page_config(
    page_title="CardioAI | Heart Health Assessment",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual theme ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f4f7fb; color: #14243a; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243b 0%, #173a50 100%);
    }
    [data-testid="stSidebar"] * { color: #eef7fb !important; }
    .hero {
        padding: 30px 34px; border-radius: 22px; color: white;
        background: linear-gradient(115deg, #10283f 0%, #176b70 100%);
        box-shadow: 0 12px 30px rgba(16,40,63,.13);
        margin-bottom: 22px;
    }
    .hero h1 { color: white; font-family: 'Manrope', sans-serif;
        font-size: 2.15rem; font-weight: 800; margin: 0 0 8px 0; }
    .hero p { color: #d9edf0; margin: 0; font-size: 1rem; }
    .eyebrow { color: #8de0d1; text-transform: uppercase; letter-spacing: 2px;
        font-size: .72rem; font-weight: 700; margin-bottom: 8px; }
    .metric-card {
        background: white; padding: 18px 20px; border-radius: 16px;
        border: 1px solid #e6edf3; box-shadow: 0 5px 18px rgba(20,36,58,.045);
        min-height: 112px;
    }
    .metric-label { color: #65758a; font-size: .82rem; font-weight: 600; }
    .metric-value { color: #14243a; font-family: 'Manrope', sans-serif;
        font-size: 1.75rem; font-weight: 800; margin-top: 5px; }
    .metric-note { color: #8290a1; font-size: .75rem; margin-top: 2px; }
    .section-title { font-family: 'Manrope', sans-serif; color: #14243a;
        font-weight: 800; font-size: 1.25rem; margin: 8px 0 4px 0; }
    .subtle { color: #68788b; font-size: .91rem; }
    .result-box {
        padding: 22px 24px; border-radius: 18px; margin: 14px 0;
        background: white; border: 1px solid #e4ebf1;
        box-shadow: 0 8px 24px rgba(20,36,58,.06);
    }
    .result-high { border-left: 6px solid #dc6b58; }
    .result-low { border-left: 6px solid #159b83; }
    .pill {
        display: inline-block; border-radius: 999px; padding: 5px 11px;
        background: #e7f5f2; color: #147c70; font-size: .75rem; font-weight: 700;
    }
    .notice {
        background: #fff8e9; border: 1px solid #f1dfb8; color: #70551b;
        padding: 13px 16px; border-radius: 12px; font-size: .86rem;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #147b78, #1b9b8d);
        border: 0; color: white; border-radius: 11px; min-height: 3rem;
        font-weight: 700; box-shadow: 0 6px 14px rgba(20,123,120,.18);
    }
    div.stButton > button[kind="primary"]:hover { background: #116c69; color: white; }
    .footer { color: #8491a0; font-size: .78rem; text-align: center;
        padding: 22px 0 8px 0; }

    /* ---------- Strong Streamlit form contrast fix ---------- */

    /* Streamlit labels can be nested several levels deep.
       Avoid relying on section.main because its DOM wrapper can vary by version. */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] *,
    [data-testid="stNumberInput"] label,
    [data-testid="stNumberInput"] label *,
    [data-testid="stSelectbox"] label,
    [data-testid="stSelectbox"] label *,
    [data-testid="stTextInput"] label,
    [data-testid="stTextInput"] label *,
    [data-testid="stSlider"] label,
    [data-testid="stSlider"] label * {
        color: #172b40 !important;
        -webkit-text-fill-color: #172b40 !important;
        opacity: 1 !important;
        font-weight: 700 !important;
    }

    /* Explicitly style the Age / numeric input text and field surface */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input {
        background: #ffffff !important;
        color: #172b40 !important;
        -webkit-text-fill-color: #172b40 !important;
        caret-color: #172b40 !important;
        border: 1px solid #b9c8d6 !important;
        border-radius: 10px !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }

    /* Numeric stepper controls */
    [data-testid="stNumberInput"] button {
        background: #edf3f8 !important;
        color: #172b40 !important;
        border-color: #cbd6e2 !important;
        opacity: 1 !important;
    }
    [data-testid="stNumberInput"] button svg {
        fill: #172b40 !important;
        color: #172b40 !important;
    }

    /* Selectbox closed state */
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #b9c8d6 !important;
        border-radius: 10px !important;
        opacity: 1 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    [data-testid="stSelectbox"] [data-baseweb="select"] input {
        color: #172b40 !important;
        -webkit-text-fill-color: #172b40 !important;
        opacity: 1 !important;
    }

    /* Dropdown menu */
    [data-baseweb="popover"],
    [data-baseweb="popover"] *,
    [role="listbox"],
    [role="option"] {
        color: #172b40 !important;
    }
    [role="option"] {
        background: #ffffff !important;
    }

    /* Form help text and captions */
    [data-testid="stTooltipIcon"],
    [data-testid="stWidgetLabel"] small {
        color: #52677e !important;
        -webkit-text-fill-color: #52677e !important;
        opacity: 1 !important;
    }

    /* Keep sidebar labels light against the dark sidebar */
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label * {
        color: #eef7fb !important;
        -webkit-text-fill-color: #eef7fb !important;
    }

    /* Keyboard focus */
    [data-testid="stNumberInput"] input:focus,
    [data-testid="stTextInput"] input:focus,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
        border-color: #16877f !important;
        box-shadow: 0 0 0 2px rgba(22,135,127,.18) !important;
    }


    /* FINAL LABEL VISIBILITY OVERRIDE — all patient form labels */
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"],
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] span,
    .stApp [data-testid="stMain"] .stNumberInput label,
    .stApp [data-testid="stMain"] .stNumberInput label p,
    .stApp [data-testid="stMain"] .stSelectbox label,
    .stApp [data-testid="stMain"] .stSelectbox label p,
    .stApp [data-testid="stMain"] label[data-testid],
    .stApp [data-testid="stMain"] label p {
        color: #14243a !important;
        -webkit-text-fill-color: #14243a !important;
        opacity: 1 !important;
        font-weight: 700 !important;
        visibility: visible !important;
    }

    /* Also cover Streamlit's BaseWeb label wrappers */
    .stApp [data-testid="stMain"] [class*="Label"],
    .stApp [data-testid="stMain"] [class*="label"] {
        color: #14243a !important;
        -webkit-text-fill-color: #14243a !important;
        opacity: 1 !important;
    }

    /* Keep labels comfortably readable on the light content background */
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] p {
        font-size: 0.96rem !important;
        line-height: 1.45 !important;
        letter-spacing: 0.01em !important;
    }

    /* Explicitly preserve light sidebar labels */
    .stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    .stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    .stApp [data-testid="stSidebar"] label,
    .stApp [data-testid="stSidebar"] label * {
        color: #eef7fb !important;
        -webkit-text-fill-color: #eef7fb !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Load existing project artifacts ----------
@st.cache_resource
def load_artifacts():
    required = [MODEL_PATH, SCALER_PATH, COLUMNS_PATH]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing)
            + ". Keep app.py and all three .pkl files in the same folder."
        )

    # These pickle/joblib files must come from a trusted source.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        expected_columns = joblib.load(COLUMNS_PATH)

    if not hasattr(model, "predict") or not hasattr(scaler, "transform"):
        raise TypeError("The saved model or scaler is not compatible with this app.")

    return model, scaler, list(expected_columns)


try:
    model, scaler, expected_columns = load_artifacts()
    artifact_error = None
except Exception as exc:
    model, scaler, expected_columns = None, None, []
    artifact_error = str(exc)


def build_model_input(values):
    """Create a one-row DataFrame in the exact saved training-column order."""
    row = {
        "Age": values["Age"],
        "RestingBP": values["RestingBP"],
        "Cholesterol": values["Cholesterol"],
        "FastingBS": values["FastingBS"],
        "MaxHR": values["MaxHR"],
        "Oldpeak": values["Oldpeak"],
        f"Sex_{values['Sex']}": 1,
        f"ChestPainType_{values['ChestPainType']}": 1,
        f"RestingECG_{values['RestingECG']}": 1,
        f"ExerciseAngina_{values['ExerciseAngina']}": 1,
        f"ST_Slope_{values['ST_Slope']}": 1,
    }
    frame = pd.DataFrame([row])

    # Preserve the exact feature schema used during model training.
    for column in expected_columns:
        if column not in frame.columns:
            frame[column] = 0

    return frame.reindex(columns=expected_columns, fill_value=0)


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🫀 CardioAI")
    st.caption("Machine learning demonstration")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Patient Assessment", "About the Model", "Dataset Overview"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**Model status**")
    if artifact_error:
        st.error("Model files unavailable")
    else:
        st.success("KNN model loaded")
    st.caption("Model: K-Nearest Neighbors")
    st.caption("Features: 15 model inputs")
    st.markdown("---")
    st.caption("Academic project • Developed by Abhishek Tiwari")


# ---------- Hero ----------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI-assisted cardiovascular research demo</div>
        <h1>Heart Health Assessment</h1>
        <p>Explore how a trained machine-learning model classifies clinical input
        patterns using the project's heart disease dataset.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if artifact_error:
    st.error(f"Unable to initialize the application: {artifact_error}")
    st.info(
        "Place knn_heart_model.pkl, heart_scaler.pkl, and heart_columns.pkl "
        "in the same directory as app.py."
    )
    st.stop()


# ---------- Page 1: Assessment ----------
if page == "Patient Assessment":
    st.markdown('<div class="section-title">Patient input</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtle">Enter the available clinical measurements. '
        'Use values from a reliable clinical record where possible.</div>',
        unsafe_allow_html=True,
    )

    with st.form("assessment_form", clear_on_submit=False):
        st.markdown("#### 01 · Basic information")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=45, step=1)
        with c2:
            sex = st.selectbox("Sex", ["M", "F"], format_func=lambda x: "Male" if x == "M" else "Female")
        with c3:
            fasting_bs = st.selectbox(
                "Fasting blood sugar > 120 mg/dL",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )

        st.markdown("#### 02 · Clinical measurements")
        c4, c5, c6 = st.columns(3)
        with c4:
            resting_bp = st.number_input(
                "Resting blood pressure (mm Hg)", min_value=60, max_value=250, value=120, step=1
            )
        with c5:
            cholesterol = st.number_input(
                "Cholesterol (mg/dL)", min_value=0, max_value=700, value=200, step=1
            )
        with c6:
            max_hr = st.number_input(
                "Maximum heart rate (bpm)", min_value=40, max_value=250, value=150, step=1
            )

        st.markdown("#### 03 · Cardiac indicators")
        c7, c8 = st.columns(2)
        with c7:
            chest_pain = st.selectbox(
                "Chest pain type",
                ["ATA", "NAP", "TA", "ASY"],
                format_func=lambda x: {
                    "ATA": "ATA · Atypical angina",
                    "NAP": "NAP · Non-anginal pain",
                    "TA": "TA · Typical angina",
                    "ASY": "ASY · Asymptomatic",
                }[x],
            )
            resting_ecg = st.selectbox(
                "Resting ECG",
                ["Normal", "ST", "LVH"],
                format_func=lambda x: {
                    "Normal": "Normal",
                    "ST": "ST-T wave abnormality",
                    "LVH": "Left ventricular hypertrophy",
                }[x],
            )
            exercise_angina = st.selectbox(
                "Exercise-induced angina",
                ["N", "Y"],
                format_func=lambda x: "No" if x == "N" else "Yes",
            )
        with c8:
            oldpeak = st.number_input(
                "Oldpeak (ST depression)", min_value=-3.0, max_value=8.0,
                value=0.0, step=0.1, format="%.1f",
                help="Enter the Oldpeak value recorded in the clinical dataset/report.",
            )
            st_slope = st.selectbox(
                "ST slope",
                ["Up", "Flat", "Down"],
                format_func=lambda x: {
                    "Up": "Up",
                    "Flat": "Flat",
                    "Down": "Down",
                }[x],
            )
            st.markdown(
                '<div class="subtle">Check the units and categories before submitting.</div>',
                unsafe_allow_html=True,
            )

        submitted = st.form_submit_button(
            "Run ML Assessment  →", type="primary", use_container_width=True
        )

    if submitted:
        if resting_bp == 0:
            st.error("Resting blood pressure must be greater than zero.")
        elif cholesterol == 0:
            st.warning(
                "Cholesterol is entered as 0. Confirm that this is the recorded value "
                "rather than a missing measurement."
            )
        else:
            patient_values = {
                "Age": int(age),
                "Sex": sex,
                "ChestPainType": chest_pain,
                "RestingBP": int(resting_bp),
                "Cholesterol": int(cholesterol),
                "FastingBS": int(fasting_bs),
                "RestingECG": resting_ecg,
                "MaxHR": int(max_hr),
                "ExerciseAngina": exercise_angina,
                "Oldpeak": float(oldpeak),
                "ST_Slope": st_slope,
            }

            try:
                input_frame = build_model_input(patient_values)
                scaled_frame = scaler.transform(input_frame)
                prediction = int(model.predict(scaled_frame)[0])

                st.session_state["latest_assessment"] = {
                    "prediction": prediction,
                    "values": patient_values,
                    "input_frame": input_frame,
                }
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")

    # Show the most recent result after form submission or page rerun.
    result = st.session_state.get("latest_assessment")
    if result:
        st.markdown("---")
        st.markdown('<div class="section-title">Assessment result</div>', unsafe_allow_html=True)

        if result["prediction"] == 1:
            st.markdown(
                """
                <div class="result-box result-high">
                    <span class="pill">MODEL CLASSIFICATION · 1</span>
                    <h2 style="color:#b84e43;margin:12px 0 5px 0;">Higher-likelihood pattern detected</h2>
                    <p style="color:#68788b;margin:0;">
                    The KNN model classified the submitted input as class 1
                    (HeartDisease = 1 in the supplied dataset).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.warning(
                "This is not a diagnosis. If you have symptoms or health concerns, "
                "seek assessment from a qualified healthcare professional."
            )
        else:
            st.markdown(
                """
                <div class="result-box result-low">
                    <span class="pill">MODEL CLASSIFICATION · 0</span>
                    <h2 style="color:#147c70;margin:12px 0 5px 0;">Lower-likelihood pattern detected</h2>
                    <p style="color:#68788b;margin:0;">
                    The KNN model classified the submitted input as class 0
                    (HeartDisease = 0 in the supplied dataset).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                "A class 0 result does not rule out heart disease or guarantee that "
                "a person is healthy. Clinical evaluation remains important."
            )

        # KNN predict_proba is shown only as a neighbour-vote share, not a clinical risk.
        if hasattr(model, "predict_proba"):
            try:
                vote_share = model.predict_proba(
                    scaler.transform(result["input_frame"])
                )[0]
                class_labels = list(model.classes_)
                class_one_index = class_labels.index(1)
                class_one_vote = float(vote_share[class_one_index])
                st.markdown("#### KNN neighbour-vote share")
                st.progress(class_one_vote)
                st.write(f"Class 1 neighbour-vote share: **{class_one_vote:.0%}**")
                st.caption(
                    "This value is the proportion of the nearest neighbours voting for "
                    "class 1. It is not a calibrated probability of disease and must "
                    "not be interpreted as an individual's medical risk."
                )
            except Exception:
                pass

        with st.expander("View submitted input summary"):
            summary = pd.DataFrame(
                [{"Clinical feature": k, "Entered value": v}
                 for k, v in result["values"].items()]
            )
            st.dataframe(summary, use_container_width=True, hide_index=True)

        st.caption(
            "Prediction generated using the saved KNN model and saved feature scaler. "
            "No patient record is sent to a backend database by this app."
        )


# ---------- Page 2: Model information ----------
elif page == "About the Model":
    st.markdown('<div class="section-title">How the prediction works</div>', unsafe_allow_html=True)
    st.markdown(
        "This version preserves the trained KNN model and preprocessing artifacts "
        "from the supplied project. It improves the user interface and input workflow; "
        "it does not retrain or replace the model."
    )

    a, b, c = st.columns(3)
    with a:
        metric_card("Algorithm", "KNN", "K-Nearest Neighbors")
    with b:
        metric_card("Neighbors", "5", "Saved model configuration")
    with c:
        metric_card("Input features", str(len(expected_columns)), "Expected model columns")

    st.markdown("#### Processing pipeline")
    steps = [
        ("01", "Clinical input", "Collect 11 user-facing clinical attributes."),
        ("02", "Feature encoding", "Convert categorical selections into the model's one-hot feature columns."),
        ("03", "Column alignment", "Match the exact 15-column schema saved during training."),
        ("04", "Scaling", "Transform the input using the saved StandardScaler."),
        ("05", "KNN inference", "Use the trained KNN classifier to predict class 0 or class 1."),
        ("06", "Result display", "Show the model class and explain its limitations."),
    ]
    for number, title, description in steps:
        st.markdown(
            f"""
            <div class="metric-card" style="margin:9px 0;min-height:0;">
                <span class="pill">{number}</span>
                <b style="margin-left:10px;color:#14243a;">{title}</b>
                <div class="subtle" style="margin:7px 0 0 0;">{description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Saved model feature schema")
    st.code(", ".join(expected_columns), language="text")
    st.markdown(
        """
        <div class="notice">
        <b>Technical note:</b> KNN is a distance-based classifier. The scaler is
        therefore applied before inference, and the input column order must match
        the order used when the model was trained.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Page 3: Dataset overview ----------
elif page == "Dataset Overview":
    st.markdown('<div class="section-title">Project dataset</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtle">Summary of the heart.csv file bundled with this project.</div>',
        unsafe_allow_html=True,
    )

    if not DATA_PATH.exists():
        st.warning("heart.csv was not found. Add it beside app.py to show dataset statistics.")
    else:
        try:
            data = pd.read_csv(DATA_PATH)
            if "HeartDisease" not in data.columns:
                st.warning("The CSV does not contain the expected HeartDisease target column.")
            else:
                total = len(data)
                positive = int((data["HeartDisease"] == 1).sum())
                negative = int((data["HeartDisease"] == 0).sum())

                x1, x2, x3 = st.columns(3)
                with x1:
                    metric_card("Total records", f"{total:,}", "Rows in heart.csv")
                with x2:
                    metric_card("Class 1", f"{positive:,}", "HeartDisease = 1")
                with x3:
                    metric_card("Class 0", f"{negative:,}", "HeartDisease = 0")

                st.markdown("#### Target distribution")
                distribution = pd.DataFrame({
                    "Target class": ["0 · No heart disease label", "1 · Heart disease label"],
                    "Records": [negative, positive],
                }).set_index("Target class")
                st.bar_chart(distribution, use_container_width=True)

                left, right = st.columns(2)
                with left:
                    st.markdown("#### Dataset preview")
                    st.dataframe(data.head(8), use_container_width=True, hide_index=True)
                with right:
                    st.markdown("#### Column information")
                    info = pd.DataFrame({
                        "Column": data.columns,
                        "Data type": [str(t) for t in data.dtypes],
                        "Missing values": data.isna().sum().values,
                    })
                    st.dataframe(info, use_container_width=True, hide_index=True)

                st.caption(
                    "Dataset statistics describe the bundled CSV only. They are not "
                    "statistics about the person entering information into the assessment."
                )
        except Exception as exc:
            st.error(f"Could not read heart.csv: {exc}")


# ---------- Footer ----------
st.markdown(
    """
    <div class="footer">
        <b>CardioAI · Academic Machine Learning Project</b><br>
        Developed by Abhishek Tiwari · Python · Streamlit · Scikit-learn · KNN<br><br>
        Educational demonstration only. Not intended for diagnosis, treatment,
        emergency triage, or clinical decision-making.
    </div>
    """,
    unsafe_allow_html=True,
)
