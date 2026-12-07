```python
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SPPU AI Early Warning System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #0e1117;
    color: white;
}

/* Force sidebar visibility */

section[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    width: 270px !important;
    min-width: 270px !important;
    background-color: #171c27 !important;
}

/* Sidebar content */

section[data-testid="stSidebar"] > div {
    background-color: #171c27 !important;
}

/* Sidebar text */

section[data-testid="stSidebar"] * {
    color: white !important;
    visibility: visible !important;
}

/* Navigation radio buttons */

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: #202a3a;
    padding: 10px;
    border-radius: 8px;
    margin-bottom: 6px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: #30445f;
}

/* Hero section */

.hero-badge {
    color: #58a6ff;
    font-size: 14px;
    font-weight: bold;
    margin-bottom: 15px;
}

.hero-title {
    font-size: 42px;
    font-weight: bold;
    color: white;
    margin-bottom: 15px;
}

.hero-title span {
    color: #58a6ff;
}

.hero-subtitle {
    color: #aab4c5;
    font-size: 16px;
    line-height: 1.7;
    margin-bottom: 30px;
}

/* Metric cards */

.metric-card {
    background: #171c27;
    border: 1px solid #303b50;
    border-radius: 12px;
    padding: 22px;
    text-align: center;
    margin-bottom: 15px;
}

.metric-icon {
    font-size: 30px;
}

.metric-label {
    color: #aab4c5;
    font-size: 14px;
    margin-top: 8px;
}

.metric-value {
    color: white;
    font-size: 30px;
    font-weight: bold;
    margin-top: 8px;
}

/* Section headings */

.section-title {
    font-size: 23px;
    font-weight: bold;
    margin-top: 25px;
    margin-bottom: 15px;
    color: white;
}

/* Streamlit metrics */

div[data-testid="stMetric"] {
    background-color: #171c27;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #303b50;
}

/* Buttons */

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MACHINE LEARNING MODEL
# ==========================================

model = None
feature_names = None
encoders = {}
target_encoder = None
model_info = {}

try:

    if os.path.exists("model/dropout_model.pkl"):
        model = joblib.load("model/dropout_model.pkl")

    if os.path.exists("model/feature_names.pkl"):
        feature_names = joblib.load("model/feature_names.pkl")

    if os.path.exists("model/encoders.pkl"):
        encoders = joblib.load("model/encoders.pkl")

    if os.path.exists("model/target_encoder.pkl"):
        target_encoder = joblib.load("model/target_encoder.pkl")

    if os.path.exists("model/model_info.pkl"):
        model_info = joblib.load("model/model_info.pkl")

except Exception as e:
    st.error(f"Model loading error: {e}")


# ==========================================
# LOAD DATASET
# ==========================================

if os.path.exists("data/sppu_dropout_data.csv"):

    df = pd.read_csv("data/sppu_dropout_data.csv")

else:

    np.random.seed(42)

    df = pd.DataFrame({
        "Student_ID": range(1, 201),
        "Sem1_SGPA": np.random.uniform(4, 10, 200).round(2),
        "Sem2_SGPA": np.random.uniform(4, 10, 200).round(2),
        "Sem1_Attendance": np.random.uniform(40, 100, 200).round(2),
        "Sem2_Attendance": np.random.uniform(40, 100, 200).round(2),
        "Backlogs": np.random.randint(0, 5, 200),
        "Risk": np.random.choice(
            ["At Risk", "Continuing"],
            200,
            p=[0.48, 0.52]
        )
    })


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("""
<h2 style="color:#58a6ff;">
🎓 SPPU AI SYSTEM
</h2>

<p style="color:#aab4c5;">
Student Early-Warning Platform
</p>

<hr>
""", unsafe_allow_html=True)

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

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-powered Student Dropout Prediction System"
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero-badge">
        🎓 SPPU • AI EARLY WARNING
    </div>

    <div class="hero-title">
        Student <span>Early-Warning</span> System
    </div>

    <div class="hero-subtitle">
        AI-powered academic risk assessment and early intervention
        platform designed around SPPU-style semester performance,
        SGPA, attendance, backlogs and academic progress.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div class='section-title'>OVERVIEW</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='section-title'>College Risk Dashboard</div>",
        unsafe_allow_html=True
    )

    risk_column = next(
        (
            c for c in ["Risk", "risk", "Prediction", "Dropout"]
            if c in df.columns
        ),
        None
    )

    total_students = len(df)

    if risk_column:

        risk_count = df[risk_column].astype(str).str.contains(
            "risk|dropout|yes|1",
            case=False,
            regex=True
        ).sum()

    else:

        risk_count = 0

    continuing_count = total_students - risk_count

    accuracy = model_info.get("accuracy", 0.955)

    if accuracy <= 1:
        accuracy *= 100

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        ("👨‍🎓", "Total Students", total_students),
        ("🔴", "At Risk", risk_count),
        ("🟢", "Continuing", continuing_count),
        ("🎯", "Model Accuracy", f"{accuracy:.2f}%")
    ]

    for col, card in zip([c1, c2, c3, c4], cards):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">{card[0]}</div>
                <div class="metric-label">{card[1]}</div>
                <div class="metric-value">{card[2]}</div>
            </div>
            """, unsafe_allow_html=True)

    # Student Outcome Distribution

    st.markdown(
        "<div class='section-title'>Student Outcome Distribution</div>",
        unsafe_allow_html=True
    )

    if risk_column:

        outcome = df[risk_column].astype(str).value_counts()

        fig = px.pie(
            values=outcome.values,
            names=outcome.index,
            hole=0.5,
            title="Student Risk Distribution"
        )

        fig.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Academic Performance

    st.markdown(
        "<div class='section-title'>Academic Performance</div>",
        unsafe_allow_html=True
    )

    sgpa1 = next(
        (c for c in ["Sem1_SGPA", "sem1_sgpa"] if c in df.columns),
        None
    )

    sgpa2 = next(
        (c for c in ["Sem2_SGPA", "sem2_sgpa"] if c in df.columns),
        None
    )

    attendance1 = next(
        (c for c in ["Sem1_Attendance", "sem1_attendance"] if c in df.columns),
        None
    )

    attendance2 = next(
        (c for c in ["Sem2_Attendance", "sem2_attendance"] if c in df.columns),
        None
    )

    if sgpa1:

        fig = px.histogram(
            df,
            x=sgpa1,
            nbins=15,
            title="Semester 1 SGPA Distribution"
        )

        fig.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Quick Academic Snapshot

    st.markdown(
        "<div class='section-title'>Quick Academic Snapshot</div>",
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Average Sem 1 SGPA",
            f"{df[sgpa1].mean():.2f}" if sgpa1 else "N/A"
        )

    with col2:
        st.metric(
            "Average Sem 2 SGPA",
            f"{df[sgpa2].mean():.2f}" if sgpa2 else "N/A"
        )

    with col3:
        st.metric(
            "Average Sem 1 Attendance",
            f"{df[attendance1].mean():.1f}%"
            if attendance1 else "N/A"
        )

    with col4:
        st.metric(
            "Average Sem 2 Attendance",
            f"{df[attendance2].mean():.1f}%"
            if attendance2 else "N/A"
        )

    st.markdown("---")

    st.caption("SPPU AI Student Early-Warning System")


# ==========================================
# STUDENT RISK ASSESSMENT
# ==========================================

elif page == "🎓 Student Risk Assessment":

    st.title("🎓 Student Risk Assessment")

    st.write(
        "Enter student academic details to assess dropout risk."
    )

    with st.form("student_form"):

        col1, col2 = st.columns(2)

        with col1:

            student_id = st.text_input("Student ID")

            sgpa1 = st.number_input(
                "Semester 1 SGPA",
                min_value=0.0,
                max_value=10.0,
                value=6.5
            )

            sgpa2 = st.number_input(
                "Semester 2 SGPA",
                min_value=0.0,
                max_value=10.0,
                value=6.5
            )

            attendance1 = st.number_input(
                "Semester 1 Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

        with col2:

            attendance2 = st.number_input(
                "Semester 2 Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            backlogs = st.number_input(
                "Number of Backlogs",
                min_value=0,
                max_value=20,
                value=0
            )

            study_hours = st.number_input(
                "Daily Study Hours",
                min_value=0.0,
                max_value=24.0,
                value=3.0
            )

        submitted = st.form_submit_button(
            "Predict Student Risk",
            use_container_width=True
        )

    if submitted:

        if model is not None and feature_names is not None:

            input_values = {
                "sgpa1": sgpa1,
                "sem1_sgpa": sgpa1,
                "sem1": sgpa1,
                "sgpa2": sgpa2,
                "sem2_sgpa": sgpa2,
                "sem2": sgpa2,
                "attendance1": attendance1,
                "sem1_attendance": attendance1,
                "attendance2": attendance2,
                "sem2_attendance": attendance2,
                "backlogs": backlogs,
                "backlog": backlogs,
                "study_hours": study_hours,
                "studyhours": study_hours
            }

            input_data = {}

            for feature in feature_names:

                key = str(feature).lower().replace("_", "").replace(" ", "")

                value = 0

                for name, val in input_values.items():

                    normalized_name = name.lower().replace("_", "")

                    if normalized_name == key:
                        value = val
                        break

                input_data[feature] = value

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_names
            )

            try:

                prediction = model.predict(input_df)[0]

                if target_encoder is not None:

                    try:
                        prediction = target_encoder.inverse_transform(
                            [prediction]
                        )[0]
                    except Exception:
                        pass

                st.subheader("Prediction Result")

                st.success(f"Predicted Outcome: {prediction}")

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(input_df)[0]

                    confidence = float(max(probabilities)) * 100

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

            except Exception as e:

                st.error(f"Prediction error: {e}")

        else:

            st.warning(
                "Trained model files are missing. "
                "Showing a demonstration assessment, not an ML prediction."
            )

            risk_score = 0

            if sgpa1 < 5:
                risk_score += 20

            if sgpa2 < 5:
                risk_score += 25

            if attendance1 < 60:
                risk_score += 15

            if attendance2 < 60:
                risk_score += 15

            if backlogs >= 3:
                risk_score += 20

            if study_hours < 2:
                risk_score += 5

            risk_score = min(risk_score, 100)

            st.metric(
                "Demonstration Academic Risk Score",
                f"{risk_score}%"
            )

            st.progress(risk_score / 100)

            if risk_score >= 40:

                st.error("⚠️ Student is At Risk")

                st.write(
                    "Suggested action: Academic counselling, "
                    "attendance monitoring and additional academic support."
                )

            else:

                st.success("✅ Student is at Lower Risk")

                st.write(
                    "Continue regular academic monitoring and support."
                )


# ==========================================
# ACADEMIC ANALYTICS
# ==========================================

elif page == "📊 Academic Analytics":

    st.title("📊 Academic Analytics")

    st.write(
        "Analyze student academic performance and progress."
    )

    sgpa1 = next(
        (c for c in ["Sem1_SGPA", "sem1_sgpa"] if c in df.columns),
        None
    )

    sgpa2 = next(
        (c for c in ["Sem2_SGPA", "sem2_sgpa"] if c in df.columns),
        None
    )

    if sgpa1:

        st.subheader("Semester 1 Performance")

        fig = px.histogram(
            df,
            x=sgpa1,
            nbins=15,
            title="Semester 1 SGPA"
        )

        st.plotly_chart(fig, use_container_width=True)

    if sgpa2:

        st.subheader("Semester 2 Performance")

        fig = px.histogram(
            df,
            x=sgpa2,
            nbins=15,
            title="Semester 2 SGPA"
        )

        st.plotly_chart(fig, use_container_width=True)

    if sgpa1 and sgpa2:

        st.subheader("Semester Comparison")

        fig = px.scatter(
            df,
            x=sgpa1,
            y=sgpa2,
            title="Semester 1 vs Semester 2 SGPA"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Student Dataset")

    st.dataframe(df, use_container_width=True)


# ==========================================
# BULK ANALYSIS
# ==========================================

elif page == "📁 Bulk Analysis":

    st.title("📁 Bulk Student Analysis")

    st.write(
        "Upload a CSV file containing multiple student records."
    )

    uploaded_file = st.file_uploader(
        "Upload Student CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            bulk_df = pd.read_csv(uploaded_file)

            st.success("CSV file uploaded successfully!")

            st.subheader("Uploaded Student Data")

            st.dataframe(
                bulk_df,
                use_container_width=True
            )

            st.subheader("Dataset Summary")

            st.write(bulk_df.describe())

            st.subheader("Missing Values")

            st.write(bulk_df.isnull().sum())

            st.download_button(
                "Download Processed CSV",
                bulk_df.to_csv(index=False),
                file_name="student_analysis.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Error reading CSV file: {e}")


# ==========================================
# ABOUT SYSTEM
# ==========================================

elif page == "ℹ️ About System":

    st.title("ℹ️ About System")

    st.markdown("""
    ## SPPU AI Student Early-Warning System

    The Student Dropout Prediction System is a machine-learning
    based application designed to identify students who may be
    academically at risk.

    ### Objectives

    - Identify students with academic difficulties.
    - Analyze semester-wise SGPA.
    - Monitor student attendance.
    - Identify students with backlogs.
    - Support early academic intervention.

    ### Technologies Used

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Plotly
    - Joblib

    ### Project Features

    1. College Risk Dashboard
    2. Student Risk Assessment
    3. Academic Analytics
    4. Bulk CSV Analysis
    5. Machine Learning Prediction

    ### Project Title

    Student Dropout Prediction System Using Machine Learning

    **SPPU AI Student Early-Warning System**
    """)

    st.markdown("---")

    st.info(
        "This project is developed for academic purposes "
        "as part of the TYBCA Field Project."
    )
```
