from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os


# ============================================================
# APP CONFIGURATION
# ============================================================

app = FastAPI(
    title="SPPU AI Student Early-Warning API",
    description="AI API for predicting student academic risk",
    version="1.0.0"
)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "model/dropout_model.pkl"
FEATURE_PATH = "model/feature_names.pkl"
ENCODER_PATH = "model/encoders.pkl"
TARGET_ENCODER_PATH = "model/target_encoder.pkl"


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURE_PATH)
    encoders = joblib.load(ENCODER_PATH)
    target_encoder = joblib.load(TARGET_ENCODER_PATH)

    print()
    print("=" * 60)
    print("SPPU AI MODEL LOADING")
    print("=" * 60)

    print("✅ Model loaded successfully")
    print("Model classes:", model.classes_)
    print("Number of features:", len(feature_names))
    print("Features:", feature_names)
    print("Encoders:", list(encoders.keys()))

    if target_encoder is not None:
        try:
            decoded_classes = target_encoder.inverse_transform(
                model.classes_
            )

            print(
                "Decoded classes:",
                list(decoded_classes)
            )

        except Exception as e:

            print(
                "⚠️ Could not decode target classes:",
                e
            )

    print("=" * 60)

except Exception as e:

    print()
    print("=" * 60)
    print("❌ ERROR LOADING MODEL")
    print("=" * 60)

    print(e)

    model = None
    feature_names = []
    encoders = {}
    target_encoder = None


# ============================================================
# STUDENT INPUT MODEL
# ============================================================

class StudentData(BaseModel):

    student_id: str

    gender: str
    course: str
    fees_status: str

    age: int = Field(
        ge=15,
        le=60
    )

    year: int = Field(
        ge=1,
        le=4
    )

    sem1_sgpa: float = Field(
        ge=0,
        le=10
    )

    sem2_sgpa: float = Field(
        ge=0,
        le=10
    )

    sem1_percentage: float = Field(
        ge=0,
        le=100
    )

    sem2_percentage: float = Field(
        ge=0,
        le=100
    )

    sem1_attendance: float = Field(
        ge=0,
        le=100
    )

    sem2_attendance: float = Field(
        ge=0,
        le=100
    )

    sem1_backlogs: int = Field(
        ge=0,
        le=30
    )

    sem2_backlogs: int = Field(
        ge=0,
        le=30
    )

    sem1_subjects_passed: int = Field(
        ge=0,
        le=30
    )

    sem2_subjects_passed: int = Field(
        ge=0,
        le=30
    )

    sem1_total_subjects: int = Field(
        ge=1,
        le=30
    )

    sem2_total_subjects: int = Field(
        ge=1,
        le=30
    )

    previous_backlogs: int = Field(
        ge=0,
        le=30
    )


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "status": "success",
        "message": "SPPU AI Student Early-Warning API is running",
        "model_loaded": model is not None
    }


# ============================================================
# MODEL INFO
# ============================================================

@app.get("/model-info")
def model_info():

    if model is None:

        raise HTTPException(
            status_code=500,
            detail="Model is not loaded"
        )

    # Decode classes
    try:

        decoded_classes = target_encoder.inverse_transform(
            model.classes_
        )

        classes = [
            str(x)
            for x in decoded_classes
        ]

    except Exception:

        classes = [
            str(x)
            for x in model.classes_
        ]

    return {

        "model":
            "Random Forest Classifier",

        "features":
            feature_names,

        "number_of_features":
            len(feature_names),

        "classes":
            classes,

        "model_classes":
            [
                int(x)
                if isinstance(x, (int, float))
                else str(x)
                for x in model.classes_
            ]

    }


# ============================================================
# HELPER: DECODE TARGET
# ============================================================

def decode_target_class(class_value):

    """
    Convert the model's numeric target class into
    its original human-readable label.

    Current model:
        0 = At Risk
        1 = Continuing
    """

    # Preferred method: saved target encoder
    if target_encoder is not None:

        try:

            decoded = target_encoder.inverse_transform(
                [class_value]
            )[0]

            return str(decoded)

        except Exception:
            pass


    # Fallback for current SPPU model
    if str(class_value) == "0":

        return "At Risk"

    if str(class_value) == "1":

        return "Continuing"

    return str(class_value)


# ============================================================
# HELPER: FIND AT-RISK PROBABILITY
# ============================================================

def get_at_risk_probability(probabilities):

    """
    Find the probability belonging to the At Risk class.

    IMPORTANT:
    Current model mapping:

        0 = At Risk
        1 = Continuing
    """

    classes = list(model.classes_)

    for index, class_value in enumerate(classes):

        class_name = decode_target_class(
            class_value
        )

        if class_name.strip().lower() == "at risk":

            return float(
                probabilities[index]
            )


    # Explicit fallback for current model
    for index, class_value in enumerate(classes):

        if str(class_value) == "0":

            return float(
                probabilities[index]
            )


    raise ValueError(
        "Could not identify the At Risk class."
    )


# ============================================================
# HELPER: ENCODE CATEGORICAL INPUT
# ============================================================

def encode_categorical_value(
    column,
    value
):

    if column not in encoders:

        raise ValueError(
            f"Encoder for {column} not found."
        )

    encoder = encoders[column]

    try:

        encoded_value = encoder.transform(
            [value]
        )[0]

        return encoded_value

    except Exception:

        allowed_values = [
            str(x)
            for x in encoder.classes_
        ]

        raise ValueError(
            f"Unknown value '{value}' for "
            f"{column}. Allowed values: "
            f"{allowed_values}"
        )


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict_student(
    student: StudentData
):

    if model is None:

        raise HTTPException(
            status_code=500,
            detail="ML model is not loaded"
        )


    try:

        # ====================================================
        # CREATE INPUT DATAFRAME
        # ====================================================

        input_data = pd.DataFrame(
            index=[0],
            columns=feature_names
        )


        # ====================================================
        # NUMERICAL FEATURES
        # ====================================================

        numerical_values = {

            "Age":
                student.age,

            "Year":
                student.year,

            "Sem1_Total_Subjects":
                student.sem1_total_subjects,

            "Sem1_Subjects_Passed":
                student.sem1_subjects_passed,

            "Sem1_Backlogs":
                student.sem1_backlogs,

            "Sem1_SGPA":
                student.sem1_sgpa,

            "Sem1_Percentage":
                student.sem1_percentage,

            "Sem1_Attendance":
                student.sem1_attendance,

            "Sem2_Total_Subjects":
                student.sem2_total_subjects,

            "Sem2_Subjects_Passed":
                student.sem2_subjects_passed,

            "Sem2_Backlogs":
                student.sem2_backlogs,

            "Sem2_SGPA":
                student.sem2_sgpa,

            "Sem2_Percentage":
                student.sem2_percentage,

            "Sem2_Attendance":
                student.sem2_attendance,

            "Previous_Backlogs":
                student.previous_backlogs
        }


        # ====================================================
        # PUT NUMERICAL VALUES INTO INPUT
        # ====================================================

        for column, value in numerical_values.items():

            if column in input_data.columns:

                input_data.loc[
                    0,
                    column
                ] = value


        # ====================================================
        # CATEGORICAL FEATURES
        # ====================================================

        categorical_values = {

            "Gender":
                student.gender,

            "Course":
                student.course,

            "Fees_Status":
                student.fees_status
        }


        # ====================================================
        # ENCODE CATEGORICAL FEATURES
        # ====================================================

        for column, value in categorical_values.items():

            if column not in input_data.columns:

                continue

            encoded_value = encode_categorical_value(
                column,
                value
            )

            input_data.loc[
                0,
                column
            ] = encoded_value


        # ====================================================
        # ENSURE CORRECT FEATURE ORDER
        # ====================================================

        input_data = input_data[
            feature_names
        ]


        # ====================================================
        # ENSURE NUMERIC DATA
        # ====================================================

        for column in feature_names:

            input_data[column] = pd.to_numeric(
                input_data[column],
                errors="coerce"
            )


        # ====================================================
        # CHECK FOR MISSING VALUES
        # ====================================================

        if input_data.isnull().any().any():

            missing_columns = (
                input_data.columns[
                    input_data.isnull().any()
                ].tolist()
            )

            raise ValueError(
                f"Missing values in: "
                f"{missing_columns}"
            )


        # ====================================================
        # DEBUG INFORMATION
        # ====================================================

        print()
        print("=" * 60)
        print("PREDICTION REQUEST")
        print("=" * 60)

        print(
            "Student ID:",
            student.student_id
        )

        print(
            "Input:"
        )

        print(
            input_data.to_dict(
                orient="records"
            )[0]
        )


        # ====================================================
        # MODEL PREDICTION
        # ====================================================

        prediction = model.predict(
            input_data
        )[0]

        probabilities = model.predict_proba(
            input_data
        )[0]


        # ====================================================
        # MODEL CLASSES
        # ====================================================

        classes = list(
            model.classes_
        )


        print(
            "Model classes:",
            classes
        )

        print(
            "Probabilities:",
            probabilities
        )


        # ====================================================
        # DECODE PREDICTION
        # ====================================================

        prediction_result = decode_target_class(
            prediction
        )


        # ====================================================
        # FIND AT-RISK PROBABILITY
        # ====================================================

        risk_probability = get_at_risk_probability(
            probabilities
        )


        risk_percentage = (
            risk_probability * 100
        )


        # ====================================================
        # RISK LEVEL
        # ====================================================

        if risk_percentage >= 70:

            risk_level = "High"

        elif risk_percentage >= 40:

            risk_level = "Medium"

        else:

            risk_level = "Low"


        # ====================================================
        # RISK FACTORS
        # ====================================================

        risk_factors = []


        # Semester 1 SGPA
        if student.sem1_sgpa < 6:

            risk_factors.append(
                "Low Semester 1 SGPA"
            )

        elif student.sem1_sgpa < 7:

            risk_factors.append(
                "Semester 1 SGPA needs attention"
            )


        # Semester 2 SGPA
        if student.sem2_sgpa < 6:

            risk_factors.append(
                "Low Semester 2 SGPA"
            )

        elif student.sem2_sgpa < 7:

            risk_factors.append(
                "Semester 2 SGPA needs attention"
            )


        # Semester 1 percentage
        if student.sem1_percentage < 50:

            risk_factors.append(
                "Low Semester 1 percentage"
            )

        elif student.sem1_percentage < 60:

            risk_factors.append(
                "Semester 1 percentage needs attention"
            )


        # Semester 2 percentage
        if student.sem2_percentage < 50:

            risk_factors.append(
                "Low Semester 2 percentage"
            )

        elif student.sem2_percentage < 60:

            risk_factors.append(
                "Semester 2 percentage needs attention"
            )


        # Semester 1 backlogs
        if student.sem1_backlogs >= 3:

            risk_factors.append(
                "High Semester 1 backlogs"
            )

        elif student.sem1_backlogs >= 1:

            risk_factors.append(
                "Semester 1 backlogs present"
            )


        # Semester 2 backlogs
        if student.sem2_backlogs >= 3:

            risk_factors.append(
                "High Semester 2 backlogs"
            )

        elif student.sem2_backlogs >= 1:

            risk_factors.append(
                "Semester 2 backlogs present"
            )


        # Semester 1 attendance
        if student.sem1_attendance < 60:

            risk_factors.append(
                "Low Semester 1 attendance"
            )

        elif student.sem1_attendance < 75:

            risk_factors.append(
                "Semester 1 attendance is below target"
            )


        # Semester 2 attendance
        if student.sem2_attendance < 60:

            risk_factors.append(
                "Low Semester 2 attendance"
            )

        elif student.sem2_attendance < 75:

            risk_factors.append(
                "Semester 2 attendance is below target"
            )


        # Previous backlogs
        if student.previous_backlogs >= 2:

            risk_factors.append(
                "Previous academic backlogs"
            )


        # Fees
        if student.fees_status.strip().lower() not in [
            "paid",
            "yes"
        ]:

            risk_factors.append(
                "Fees are not up to date"
            )


        # Subject pass rate
        if student.sem1_total_subjects > 0:

            sem1_pass_rate = (
                student.sem1_subjects_passed /
                student.sem1_total_subjects
            )

            if sem1_pass_rate < 0.60:

                risk_factors.append(
                    "Low Semester 1 subject pass rate"
                )


        if student.sem2_total_subjects > 0:

            sem2_pass_rate = (
                student.sem2_subjects_passed /
                student.sem2_total_subjects
            )

            if sem2_pass_rate < 0.60:

                risk_factors.append(
                    "Low Semester 2 subject pass rate"
                )


        # ====================================================
        # RECOMMENDATIONS
        # ====================================================

        if risk_level == "High":

            recommendations = [

                "Immediate academic counseling",

                "Weekly academic monitoring",

                "Identify weak subjects",

                "Provide additional academic support",

                "Review attendance and backlog issues"

            ]

        elif risk_level == "Medium":

            recommendations = [

                "Schedule academic counseling",

                "Monitor academic performance",

                "Provide support for weak subjects",

                "Monitor attendance regularly",

                "Review progress every 2–4 weeks"

            ]

        else:

            recommendations = [

                "Continue normal academic monitoring",

                "Encourage consistent performance",

                "Maintain regular faculty interaction"

            ]


        # ====================================================
        # DEBUG RESULT
        # ====================================================

        print(
            "Decoded prediction:",
            prediction_result
        )

        print(
            "At Risk probability:",
            round(
                risk_percentage,
                2
            ),
            "%"
        )

        print(
            "Risk level:",
            risk_level
        )

        print(
            "Risk factors:",
            risk_factors
        )

        print("=" * 60)


        # ====================================================
        # FINAL RESPONSE
        # ====================================================

        return {

            "student_id":
                student.student_id,

            "prediction":
                prediction_result,

            "risk_probability":
                round(
                    risk_percentage,
                    2
                ),

            "risk_level":
                risk_level,

            "risk_factors":
                risk_factors,

            "recommendations":
                recommendations

        }


    except ValueError as e:

        print()
        print(
            "❌ Validation / Prediction Error:"
        )
        print(e)

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


    except Exception as e:

        print()
        print(
            "❌ Prediction Error:"
        )
        print(e)

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# SERVER MESSAGE
# ============================================================

print()

print("=" * 60)

print(
    "🎓 SPPU AI STUDENT EARLY-WARNING API"
)

print("=" * 60)

print(
    "API ready"
)

print(
    "Target mapping: 0 = At Risk | 1 = Continuing"
)

print("=" * 60)