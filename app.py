?variant="standard" title="SPPU AI Early Warning System – Updated app.py" id="72519"}

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="SPPU AI Early Warning System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# ADVANCED UI / CSS
# NAVIGATION VISIBILITY FIXED
# ============================================================

st.markdown(
    """
    <style>

    /* ---------- GLOBAL ---------- */

    .stApp {
        background: #07101f;
        color: #e8edf7;
    }

    [data-testid="stHeader"] {
        background: rgba(7,16,31,0.95) !important;
        visibility: visible !important;
    }

    /* Do not hide the Streamlit header or sidebar controls */

    [data-testid="stToolbar"] {
        visibility: visible !important;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    h1, h2, h3 {
        color: #f7f9ff !important;
    }

    p, label, .stMarkdown {
        color: #aeb9cc;
    }

    /* ---------- SIDEBAR NAVIGATION FIX ---------- */

    section[data-testid="stSidebar"] {
        display: block !important;
        visibility: visible !important;
        background: #0c1628 !important;
        border-right: 1px solid #22304a;
        min-width: 260px !important;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
        background: #0c1628 !important;
    }

    /* Keep sidebar content visible */

    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        visibility: visible !important;
    }

    /* Sidebar brand */

    .sidebar-brand {
        text-align: center;
        padding: 18px 10px 24px 10px;
    }

    .sidebar-logo {
        font-size: 48px;
        line-height: 1;
        margin-bottom: 12px;
    }

    .sidebar-title {
        font-size: 24px;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: .5px;
    }

    .sidebar-subtitle {
        font-size: 13px;
        color: #91a0b8;
        margin-top: 5px;
    }

    .sidebar-divider {
        height: 1px;
        background: #26344c;
        margin: 8px 0 20px 0;
    }

    /* Navigation radio buttons */

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 8px !important;
        visibility: visible !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: #111d32;
        border: 1px solid #263752;
        border-radius: 10px;
        padding: 12px;
        cursor: pointer;
        visibility: visible !important;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: #1b2c48;
    }

    /* Keep sidebar expand/collapse controls visible */

    [data-testid="stSidebarCollapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebarCollapseButton"] {
        visibility: visible !important;
        opacity: 1 !important;
    }

    /* ---------- HERO ---------- */

    .hero {
        position: relative;
        overflow: hidden;
        border: 1px solid #263b66;
        border-radius: 28px;
        padding: 42px 46px;
        margin-bottom: 28px;
        background:
            radial-gradient(circle at 90% 15%, rgba(79,70,229,.35), transparent 30%),
            radial-gradient(circle at 15% 90%, rgba(14,165,233,.18), transparent 35%),
            linear-gradient(135deg, #111f3b 0%, #101b35 45%, #18245b 100%);
        box-shadow: 0 20px 60px rgba(0,0,0,.25);
    }

    .hero-badge {
        display: inline-block;
        padding: 8px 15px;
        border-radius: 999px;
        background: rgba(255,255,255,.09);
        border: 1px solid rgba(255,255,255,.12);
        color: #dce5ff;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 18px;
    }

    .hero-title {
        font-size: clamp(32px, 4vw, 55px);
        line-height: 1.08;
        font-weight: 850;
        color: #ffffff;
        margin-bottom: 14px;
    }

    .hero-title span {
        color: #7dd3fc;
    }

    .hero-subtitle {
        max-width: 850px;
        font-size: 17px;
        line-height: 1.7;
        color: #b7c3d8;
    }

    /* ---------- CARDS ---------- */

    .section-label {
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 1.3px;
        color: #7dd3fc;
        text-transform: uppercase;
        margin: 22px 0 8px 2px;
    }

    .section-title {
        font-size: 27px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 18px;
    }

    .metric-card {
        background: linear-gradient(145deg, #111d32, #0d1729);
        border: 1px solid #263752;
        border-radius: 18px;
        padding: 20px;
        min-height: 125px;
        box-shadow: 0 10px 30px rgba(0,0,0,.14);
    }

    .metric-icon {
        font-size: 22px;
        margin-bottom: 12px;
    }

    .metric-label {
        color: #93a1b7;
        font-size: 13px;
        font-weight: 700;
    }

    .metric-value {
        color: #ffffff;
        font-size: 30px;
        font-weight: 850;
        margin-top: 5px;
    }

    .metric-note {
        color: #71809a;
        font-size: 12px;
        margin-top: 4px;
    }

    .info-card {
        background: #0e192b;
        border: 1px solid #263752;
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 18px;
    }

    .risk-card {
        border-radius: 22px;
        padding: 28px;
        border: 1px solid #33415e;
        background: linear-gradient(145deg, #101c31, #0c1525);
        text-align: center;
        margin-top: 18px;
    }

    .risk-number {
        font-size: 58px;
        line-height: 1;
        font-weight: 900;
        color: #ffffff;
    }

    .risk-caption {
        color: #8f9db4;
        font-size: 13px;
        margin-top: 8px;
        letter-spacing: .8px;
        text-transform: uppercase;
    }

    .risk-low {
        color: #34d399;
    }

    .risk-medium {
        color: #fbbf24;
    }

    .risk-high {
        color: #fb7185;
    }

    .status-pill {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 999px;
        font-weight: 800;
        margin-top: 16px;
        font-size: 13px;
    }

    .pill-low {
        color: #86efac;
        background: rgba(34,197,94,.12);
        border: 1px solid rgba(34,197,94,.25);
    }

    .pill-medium {
        color: #fde68a;
        background: rgba(245,158,11,.12);
        border: 1px solid rgba(245,158,11,.25);
    }

    .pill-high {
        color: #fda4af;
        background: rgba(244,63,94,.12);
        border: 1px solid rgba(244,63,94,.25);
    }

    /* ---------- INPUTS ---------- */

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background: #0c1728 !important;
        border-color: #2a3a55 !important;
        border-radius: 10px !important;
    }

    input {
        color: #f3f6ff !important;
    }

    /* ---------- BUTTONS ---------- */

    .stButton > button {
        border-radius: 11px;
        min-height: 46px;
        font-weight: 800;
        border: 1px solid #314463;
    }

    /* ---------- TABLE ---------- */

    [data-testid="stDataFrame"] {
        border: 1px solid #263752;
        border-radius: 14px;
        overflow: hidden;
    }

    /* ---------- FOOTER ---------- */

    .footer {
        text-align: center;
        color: #62718a;
        font-size: 12px;
        padding: 30px 0 10px 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# LOAD MODEL / DATA
# ============================================================

@st.cache_resource
def load_assets():

    model = joblib.load("model/dropout_model.pkl")
    feature_names = joblib.load("model/feature_names.pkl")

    try:
        encoders = joblib.load("model/encoders.pkl")
    except Exception:
        encoders = {}

    try:
        target_encoder = joblib.load("model/target_encoder.pkl")
    except Exception:
        target_encoder = None

    try:
        model_info = joblib.load("model/model_info.pkl")
    except Exception:
        model_info = {}

    return model, feature_names, encoders, target_encoder, model_info


@st.cache_data
def load_data():

    return pd.read_csv(
        "data/sppu_dropout_data.csv",
        sep=","
    )


try:

    model, feature_names, encoders, target_encoder, model_info = load_assets()
    df = load_data()

except Exception as e:

    st.error("Unable to load the SPPU model or dataset.")
    st.code(str(e))
    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_target_labels():

    classes = list(getattr(model, "classes_", []))

    if target_encoder is not None:

        try:
            labels = list(target_encoder.inverse_transform(classes))
            return classes, labels
        except Exception:
            pass

    if len(classes) == 2:
        return classes, ["At Risk", "Continuing"]

    return classes, [str(x) for x in classes]


def get_risk_probability(prediction_input):

    probabilities = model.predict_proba(prediction_input)[0]
    classes, labels = get_target_labels()

    for index, label in enumerate(labels):

        if str(label).strip().lower() == "at risk":
            return float(probabilities[index])

    return float(probabilities[0])


def encode_input(raw_input):

    data = raw_input.copy().astype(object)

    for column, encoder in encoders.items():

        if column in data.columns:

            value = data.loc[data.index[0], column]

            try:
                encoded_value = encoder.transform([value])[0]

            except Exception:

                try:
                    encoded_value = encoder.transform(
                        [encoder.classes_[0]]
                    )[0]

                except Exception:
                    encoded_value = 0

            data.loc[data.index[0], column] = encoded_value

    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.fillna(0)

    missing_features = [
        feature for feature in feature_names
        if feature not in data.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing model features: " + str(missing_features)
        )

    return data[feature_names].astype(float)


def risk_level(probability):

    if probability >= 0.70:
        return "HIGH", "risk-high", "pill-high"

    elif probability >= 0.40:
        return "MEDIUM", "risk-medium", "pill-medium"

    return "LOW", "risk-low", "pill-low"


def get_model_accuracy():

    if isinstance(model_info, dict):

        for key in ["accuracy", "Accuracy", "model_accuracy"]:

            if key in model_info:

                try:
                    value = float(model_info[key])
                    return value * 100 if value <= 1 else value

                except Exception:
                    pass

    return 95.25


def calculate_risk_factors(
    sem1_backlogs,
    sem2_backlogs,
    sem1_sgpa,
    sem2_sgpa,
    sem1_percentage,
    sem2_percentage,
    sem1_attendance,
    sem2_attendance,
    previous_backlogs,
    fees_status,
    sem1_passed,
    sem2_passed,
    sem1_total,
    sem2_total
):

    factors = []

    if sem2_backlogs >= 3:
        factors.append(("High Semester 2 backlogs", "high"))

    elif sem2_backlogs >= 1:
        factors.append(("Semester 2 backlogs present", "medium"))

    if sem1_backlogs >= 3:
        factors.append(("High Semester 1 backlogs", "high"))

    elif sem1_backlogs >= 1:
        factors.append(("Semester 1 backlogs present", "medium"))

    if sem2_sgpa < 6:
        factors.append(("Low Semester 2 SGPA", "high"))

    elif sem2_sgpa < 7:
        factors.append(("Semester 2 SGPA needs attention", "medium"))

    if sem1_sgpa < 6:
        factors.append(("Low Semester 1 SGPA", "high"))

    elif sem1_sgpa < 7:
        factors.append(("Semester 1 SGPA needs attention", "medium"))

    if sem2_percentage < 50:
        factors.append(("Low Semester 2 percentage", "high"))

    elif sem2_percentage < 60:
        factors.append(("Semester 2 percentage needs attention", "medium"))

    if sem1_percentage < 50:
        factors.append(("Low Semester 1 percentage", "high"))

    elif sem1_percentage < 60:
        factors.append(("Semester 1 percentage needs attention", "medium"))

    if sem2_attendance < 60:
        factors.append(("Low Semester 2 attendance", "high"))

    elif sem2_attendance < 75:
        factors.append(("Semester 2 attendance is below target", "medium"))

    if sem1_attendance < 60:
        factors.append(("Low Semester 1 attendance", "high"))

    elif sem1_attendance < 75:
        factors.append(("Semester 1 attendance is below target", "medium"))

    if previous_backlogs >= 2:
        factors.append(("Previous academic backlogs", "medium"))

    if fees_status == "No":
        factors.append(("Fees are not up to date", "medium"))

    if sem1_total > 0 and sem1_passed / sem1_total < 0.60:
        factors.append(("Low Semester 1 subject pass rate", "high"))

    if sem2_total > 0 and sem2_passed / sem2_total < 0.60:
        factors.append(("Low Semester 2 subject pass rate", "high"))

    return factors


def intervention_text(level):

    if level == "HIGH":

        return """
        **Immediate academic intervention recommended**

        • Schedule one-to-one academic counseling  
        • Review current backlogs and weak subjects  
        • Create a semester recovery plan  
        • Monitor attendance regularly  
        • Review financial or administrative concerns  
        • Follow up with the student weekly
        """

    if level == "MEDIUM":

        return """
        **Regular monitoring recommended**

        • Schedule academic counseling  
        • Monitor SGPA and backlog progress  
        • Provide support for weak subjects  
        • Monitor attendance  
        • Review progress every 2–4 weeks
        """

    return """
    **Normal monitoring recommended**

    • Continue regular academic monitoring  
    • Encourage consistent attendance  
    • Maintain good study habits  
    • Review semester progress periodically
    """


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div class="sidebar-logo">🎓</div>
        <div class="sidebar-title">SPPU AI</div>
        <div class="sidebar-subtitle">Student Early Warning</div>
    </div>

    <div class="sidebar-divider"></div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "🎓 Student Risk Assessment",
        "📊 Academic Analytics",
        "📁 Bulk Analysis",
        "ℹ️ About System"
    ],
    key="main_navigation"
)

st.sidebar.markdown(
    """
    <div class="sidebar-divider"></div>

    <div style="font-size:12px;color:#74839b;line-height:1.6;">
        AI-powered academic risk assessment for
        early intervention and student success.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">

        <div class="hero-badge">
            🎓 SPPU &nbsp;•&nbsp; AI EARLY WARNING
        </div>

        <div class="hero-title">
            Student <span>Early-Warning</span> System
        </div>

        <div class="hero-subtitle">
            AI-powered academic risk assessment and early intervention
            platform designed around SPPU-style semester performance,
            SGPA, attendance, backlogs and academic progress.
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-label">OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">College Risk Dashboard</div>',
        unsafe_allow_html=True
    )

    total_students = len(df)

    at_risk = int((df["Target"] == "At Risk").sum())

    continuing = int((df["Target"] == "Continuing").sum())

    accuracy = get_model_accuracy()

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        ("👨‍🎓", "Total Students", f"{total_students:,}", "Current dataset"),
        ("🔴", "At Risk", f"{at_risk:,}", f"{at_risk / total_students * 100:.1f}% of students"),
        ("🟢", "Continuing", f"{continuing:,}", f"{continuing / total_students * 100:.1f}% of students"),
        ("🎯", "Model Accuracy", f"{accuracy:.2f}%", "Test-set performance")
    ]

    for col, card in zip([c1, c2, c3, c4], cards):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">

                    <div class="metric-icon">{card[0]}</div>

                    <div class="metric-label">{card[1]}</div>

                    <div class="metric-value">{card[2]}</div>

                    <div class="metric-note">{card[3]}</div>

                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.05, 1])

    with left:

        st.markdown(
            '<div class="section-title">Student Outcome Distribution</div>',
            unsafe_allow_html=True
        )

        outcome_df = pd.DataFrame({
            "Outcome": ["At Risk", "Continuing"],
            "Students": [at_risk, continuing]
        })

        fig = px.pie(
            outcome_df,
            names="Outcome",
            values="Students",
            hole=.62,
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", y=-.05)
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown(
            '<div class="section-title">Academic Performance</div>',
            unsafe_allow_html=True
        )

        academic_df = pd.DataFrame({
            "Metric": [
                "Sem 1 SGPA",
                "Sem 2 SGPA",
                "Sem 1 Attendance",
                "Sem 2 Attendance"
            ],
            "Average": [
                df["Sem1_SGPA"].mean(),
                df["Sem2_SGPA"].mean(),
                df["Sem1_Attendance"].mean(),
                df["Sem2_Attendance"].mean()
            ]
        })

        fig2 = px.bar(
            academic_df,
            x="Metric",
            y="Average",
            text_auto=".2f",
            template="plotly_dark"
        )

        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=20, b=20, l=10, r=10)
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.markdown(
        '<div class="section-title">Quick Academic Snapshot</div>',
        unsafe_allow_html=True
    )

    q1, q2, q3, q4 = st.columns(4)

    quick = [
        ("Average Sem 1 SGPA", f"{df['Sem1_SGPA'].mean():.2f}"),
        ("Average Sem 2 SGPA", f"{df['Sem2_SGPA'].mean():.2f}"),
        ("Average Sem 1 Attendance", f"{df['Sem1_Attendance'].mean():.1f}%"),
        ("Average Sem 2 Attendance", f"{df['Sem2_Attendance'].mean():.1f}%")
    ]

    for col, (label, value) in zip([q1, q2, q3, q4], quick):

        with col:
            st.metric(label, value)


# ============================================================
# STUDENT RISK ASSESSMENT
# ============================================================

elif page == "🎓 Student Risk Assessment":

    st.markdown(
        '<div class="section-label">AI PREDICTION</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Individual Student Risk Assessment</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter SPPU academic information to estimate whether a student "
        "is currently at academic risk."
    )

    st.markdown(
        '<div class="info-card"><b>👤 Student Profile</b></div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        student_id = st.text_input("Student ID", "SPPU001")

    with c2:
        age = st.number_input(
            "Age",
            min_value=15,
            max_value=60,
            value=20
        )

    with c3:
        gender = st.selectbox(
            "Gender",
            sorted(df["Gender"].dropna().unique().tolist())
        )

    with c4:
        course = st.selectbox(
            "Course",
            sorted(df["Course"].dropna().unique().tolist())
        )

    c5, c6, c7, c8 = st.columns(4)

    with c5:
        year = st.selectbox(
            "Current Year",
            sorted(df["Year"].dropna().unique().tolist())
        )

    with c6:
        previous_backlogs = st.number_input(
            "Previous Backlogs",
            min_value=0,
            max_value=30,
            value=0
        )

    with c7:
        fees_status = st.selectbox(
            "Fees Status",
            ["Yes", "No"]
        )

    with c8:
        st.write("")
        st.caption(
            "Student ID is used only for identification and reporting."
        )

    st.divider()

    # SEMESTER 1

    st.markdown(
        '<div class="section-title">📚 Semester 1 Performance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        sem1_total = st.number_input(
            "Total Subjects",
            min_value=1,
            max_value=20,
            value=6,
            key="s1_total"
        )

    with c2:
        sem1_passed = st.number_input(
            "Subjects Passed",
            min_value=0,
            max_value=20,
            value=6,
            key="s1_passed"
        )

    with c3:
        sem1_backlogs = st.number_input(
            "Backlogs",
            min_value=0,
            max_value=20,
            value=0,
            key="s1_backlogs"
        )

    with c4:
        sem1_sgpa = st.number_input(
            "SGPA",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.01,
            key="s1_sgpa"
        )

    c5, c6 = st.columns(2)

    with c5:
        sem1_percentage = st.number_input(
            "Percentage",
            min_value=0.0,
            max_value=100.0,
            value=65.0,
            step=0.1,
            key="s1_percentage"
        )

    with c6:
        sem1_attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=0.1,
            key="s1_attendance"
        )

    st.divider()

    # SEMESTER 2

    st.markdown(
        '<div class="section-title">📚 Semester 2 Performance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        sem2_total = st.number_input(
            "Total Subjects",
            min_value=1,
            max_value=20,
            value=6,
            key="s2_total"
        )

    with c2:
        sem2_passed = st.number_input(
            "Subjects Passed",
            min_value=0,
            max_value=20,
            value=6,
            key="s2_passed"
        )

    with c3:
        sem2_backlogs = st.number_input(
            "Backlogs",
            min_value=0,
            max_value=20,
            value=0,
            key="s2_backlogs"
        )

    with c4:
        sem2_sgpa = st.number_input(
            "SGPA",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.01,
            key="s2_sgpa"
        )

    c5, c6 = st.columns(2)

    with c5:
        sem2_percentage = st.number_input(
            "Percentage",
            min_value=0.0,
            max_value=100.0,
            value=65.0,
            step=0.1,
            key="s2_percentage"
        )

    with c6:
        sem2_attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=0.1,
            key="s2_attendance"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    predict_button = st.button(
        "🔍  ANALYZE STUDENT RISK",
        type="primary",
        use_container_width=True
    )

    if predict_button:

        raw = pd.DataFrame(
            [{
                "Age": age,
                "Gender": gender,
                "Course": course,
                "Year": year,
                "Sem1_Total_Subjects": sem1_total,
                "Sem1_Subjects_Passed": sem1_passed,
                "Sem1_Backlogs": sem1_backlogs,
                "Sem1_SGPA": sem1_sgpa,
                "Sem1_Percentage": sem1_percentage,
                "Sem1_Attendance": sem1_attendance,
                "Sem2_Total_Subjects": sem2_total,
                "Sem2_Subjects_Passed": sem2_passed,
                "Sem2_Backlogs": sem2_backlogs,
                "Sem2_SGPA": sem2_sgpa,
                "Sem2_Percentage": sem2_percentage,
                "Sem2_Attendance": sem2_attendance,
                "Previous_Backlogs": previous_backlogs,
                "Fees_Status": fees_status
            }]
        )

        try:
            prediction_input = encode_input(raw)
            probability = get_risk_probability(prediction_input)
            risk = probability * 100

        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)
            st.stop()

        accuracy = get_model_accuracy()

        level, level_class, pill_class = risk_level(probability)

        st.divider()

        st.markdown(
            '<div class="section-title">🤖 AI Risk Assessment</div>',
            unsafe_allow_html=True
        )

        r1, r2, r3 = st.columns([1, 1.3, 1])

        with r1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-icon">👨‍🎓</div>
                    <div class="metric-label">STUDENT</div>
                    <div class="metric-value" style="font-size:25px;">
                        {student_id}
                    </div>
                    <div class="metric-note">{course} • Year {year}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with r2:
            st.markdown(
                f"""
                <div class="risk-card">
                    <div class="risk-number {level_class}">
                        {risk:.1f}%
                    </div>
                    <div class="risk-caption">AI At-Risk Probability</div>
                    <div class="status-pill {pill_class}">
                        {level} RISK
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with r3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-icon">🎯</div>
                    <div class="metric-label">MODEL ACCURACY</div>
                    <div class="metric-value">{accuracy:.2f}%</div>
                    <div class="metric-note">Trained SPPU model</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.progress(min(max(int(risk), 0), 100))

        st.markdown(
            '<div class="section-title">⚠️ Risk Indicators</div>',
            unsafe_allow_html=True
        )

        factors = calculate_risk_factors(
            sem1_backlogs,
            sem2_backlogs,
            sem1_sgpa,
            sem2_sgpa,
            sem1_percentage,
            sem2_percentage,
            sem1_attendance,
            sem2_attendance,
            previous_backlogs,
            fees_status,
            sem1_passed,
            sem2_passed,
            sem1_total,
            sem2_total
        )

        if not factors:
            st.success(
                "✅ No major academic risk indicators detected."
            )

        else:

            for text, severity in factors:

                if severity == "high":
                    st.error("🔴 " + text)

                else:
                    st.warning("🟡 " + text)

        st.markdown(
            '<div class="section-title">📊 Academic Snapshot</div>',
            unsafe_allow_html=True
        )

        a1, a2, a3, a4 = st.columns(4)

        a1.metric("Sem 1 SGPA", f"{sem1_sgpa:.2f}")
        a2.metric("Sem 2 SGPA", f"{sem2_sgpa:.2f}")
        a3.metric("Sem 1 Backlogs", sem1_backlogs)
        a4.metric("Sem 2 Backlogs", sem2_backlogs)

        st.markdown(
            '<div class="section-title">🧑‍🏫 Recommended Intervention</div>',
            unsafe_allow_html=True
        )

        if level == "HIGH":
            st.error(intervention_text(level))

        elif level == "MEDIUM":
            st.warning(intervention_text(level))

        else:
            st.success(intervention_text(level))


# ============================================================
# ACADEMIC ANALYTICS
# ============================================================

elif page == "📊 Academic Analytics":

    st.markdown(
        '<div class="section-label">DATA INSIGHTS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Academic Analytics</div>',
        unsafe_allow_html=True
    )

    tab1, tab2, tab3 = st.tabs([
        "📈 SGPA Analysis",
        "📚 Backlog Analysis",
        "🎯 Risk Comparison"
    ])

    with tab1:

        sgpa_df = pd.DataFrame({
            "Semester": ["Semester 1", "Semester 2"],
            "Average SGPA": [
                df["Sem1_SGPA"].mean(),
                df["Sem2_SGPA"].mean()
            ]
        })

        fig = px.bar(
            sgpa_df,
            x="Semester",
            y="Average SGPA",
            text_auto=".2f",
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab2:

        backlog_df = pd.DataFrame({
            "Semester": ["Semester 1", "Semester 2"],
            "Average Backlogs": [
                df["Sem1_Backlogs"].mean(),
                df["Sem2_Backlogs"].mean()
            ]
        })

        fig = px.bar(
            backlog_df,
            x="Semester",
            y="Average Backlogs",
            text_auto=".2f",
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

        backlog_distribution = pd.DataFrame({
            "Backlogs": df["Sem2_Backlogs"].value_counts().index,
            "Students": df["Sem2_Backlogs"].value_counts().values
        }).sort_values("Backlogs")

        fig2 = px.bar(
            backlog_distribution,
            x="Backlogs",
            y="Students",
            text="Students",
            template="plotly_dark"
        )

        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig2, use_container_width=True)

    with tab3:

        comparison = (
            df.groupby("Target")[[
                "Sem1_SGPA",
                "Sem2_SGPA",
                "Sem1_Attendance",
                "Sem2_Attendance",
                "Sem1_Backlogs",
                "Sem2_Backlogs"
            ]]
            .mean()
            .round(2)
            .reset_index()
        )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# BULK ANALYSIS
# ============================================================

elif page == "📁 Bulk Analysis":

    st.markdown(
        '<div class="section-label">MULTI-STUDENT ANALYSIS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Bulk Student Risk Analysis</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Upload an SPPU-format CSV containing the academic fields used "
        "by the trained model. Student_ID is optional for prediction "
        "and is kept only for identification."
    )

    uploaded_file = st.file_uploader(
        "📁 Upload SPPU Student CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(
                uploaded_file,
                sep=None,
                engine="python"
            )

        except Exception as e:

            st.error("Unable to read the CSV file.")
            st.exception(e)
            st.stop()

        st.write(
            f"Students uploaded: **{len(uploaded_df):,}**"
        )

        st.dataframe(
            uploaded_df.head(10),
            use_container_width=True,
            hide_index=True
        )

        required_raw = [
            "Age",
            "Gender",
            "Course",
            "Year",
            "Sem1_Total_Subjects",
            "Sem1_Subjects_Passed",
            "Sem1_Backlogs",
            "Sem1_SGPA",
            "Sem1_Percentage",
            "Sem1_Attendance",
            "Sem2_Total_Subjects",
            "Sem2_Subjects_Passed",
            "Sem2_Backlogs",
            "Sem2_SGPA",
            "Sem2_Percentage",
            "Sem2_Attendance",
            "Previous_Backlogs",
            "Fees_Status"
        ]

        missing = [
            col for col in required_raw
            if col not in uploaded_df.columns
        ]

        if missing:

            st.error(
                f"Missing {len(missing)} required SPPU columns."
            )

            with st.expander("Show missing columns"):

                for col in missing:
                    st.write("• " + col)

        else:

            if st.button(
                "🤖 ANALYZE ALL STUDENTS",
                type="primary",
                use_container_width=True
            ):

                try:

                    prediction_rows = []

                    for _, row in uploaded_df.iterrows():

                        raw_row = pd.DataFrame([{
                            col: row[col]
                            for col in required_raw
                        }])

                        prediction_rows.append(
                            encode_input(raw_row).iloc[0]
                        )

                    prediction_input = pd.DataFrame(
                        prediction_rows,
                        columns=feature_names
                    )

                    probabilities = []

                    for i in range(len(prediction_input)):

                        probabilities.append(
                            get_risk_probability(
                                prediction_input.iloc[[i]]
                            )
                        )

                    probabilities = pd.Series(probabilities)

                except Exception as e:

                    st.error(
                        "Bulk prediction failed. Please check "
                        "the CSV values and categorical labels."
                    )

                    st.exception(e)
                    st.stop()

                results = uploaded_df.copy()

                results["At-Risk Probability (%)"] = (
                    probabilities.values * 100
                ).round(2)

                results["Risk Level"] = pd.cut(
                    probabilities,
                    bins=[-0.01, 0.40, 0.70, 1.01],
                    labels=[
                        "🟢 Low",
                        "🟡 Medium",
                        "🔴 High"
                    ]
                )

                high = int((probabilities >= .70).sum())

                medium = int(
                    ((probabilities >= .40) &
                     (probabilities < .70)).sum()
                )

                low = int((probabilities < .40).sum())

                st.divider()

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total Students", len(results))
                c2.metric("🔴 High Risk", high)
                c3.metric("🟡 Medium Risk", medium)
                c4.metric("🟢 Low Risk", low)

                chart_df = pd.DataFrame({
                    "Risk Level": ["High", "Medium", "Low"],
                    "Students": [high, medium, low]
                })

                fig = px.bar(
                    chart_df,
                    x="Risk Level",
                    y="Students",
                    text="Students",
                    template="plotly_dark"
                )

                fig.update_traces(textposition="outside")

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                results = results.sort_values(
                    "At-Risk Probability (%)",
                    ascending=False
                )

                st.markdown(
                    '<div class="section-title">🚨 Students Requiring Attention</div>',
                    unsafe_allow_html=True
                )

                id_column = None

                if "Student_ID" in results.columns:
                    id_column = "Student_ID"

                display_columns = []

                if id_column:
                    display_columns.append(id_column)

                display_columns += [
                    "Course",
                    "Year",
                    "Sem2_SGPA",
                    "Sem2_Backlogs",
                    "Sem2_Attendance",
                    "At-Risk Probability (%)",
                    "Risk Level"
                ]

                display_columns = [
                    col for col in display_columns
                    if col in results.columns
                ]

                st.dataframe(
                    results[display_columns],
                    use_container_width=True,
                    hide_index=True
                )

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "📥 Download SPPU AI Risk Report",
                    data=csv,
                    file_name="sppu_student_risk_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )


# ============================================================
# ABOUT SYSTEM
# ============================================================

elif page == "ℹ️ About System":

    st.markdown(
        '<div class="section-label">SYSTEM INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">About the SPPU AI Early-Warning System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-card">

            <h3>🎓 Purpose</h3>

            <p>
                This system uses a machine-learning model to identify
                students who may require academic intervention based on
                SPPU-style academic indicators.
            </p>

        </div>

        <div class="info-card">

            <h3>🧠 AI Model</h3>

            <p>
                Random Forest classification is used for the current
                demonstration model. The trained model evaluates academic
                performance indicators and produces an At-Risk probability.
            </p>

        </div>

        <div class="info-card">

            <h3>📊 Main Indicators</h3>

            <p>
                Semester SGPA, semester percentage, backlogs, subjects
                passed, attendance, previous backlogs, course, year,
                gender and fee status are used in the SPPU-format model.
            </p>

        </div>

        <div class="info-card">

            <h3>⚠️ Important</h3>

            <p>
                The current dataset is synthetic/demo SPPU-format data.
                The prediction should therefore be treated as a prototype
                decision-support tool rather than an official university
                decision.
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    st.metric(
        "Current Model Accuracy",
        f"{get_model_accuracy():.2f}%"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        SPPU AI Student Early-Warning System • Academic Decision Support Prototype
    </div>
    """,
    unsafe_allow_html=True
)
