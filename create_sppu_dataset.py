import pandas as pd
import numpy as np
import os

# =====================================================
# SPPU SYNTHETIC STUDENT DATASET
# =====================================================

np.random.seed(42)

# Number of students
N = 2000

# =====================================================
# BASIC INFORMATION
# =====================================================

student_id = [
    f"SPPU{str(i).zfill(5)}"
    for i in range(1, N + 1)
]

age = np.random.randint(18, 26, N)

gender = np.random.choice(
    ["Male", "Female"],
    N,
    p=[0.55, 0.45]
)

course = np.random.choice(
    [
        "BCA",
        "BCS",
        "BBA",
        "B.Com",
        "BA",
        "B.Sc",
        "B.Tech"
    ],
    N
)

year = np.random.choice(
    [1, 2, 3],
    N,
    p=[0.35, 0.35, 0.30]
)

# =====================================================
# SEMESTER 1
# =====================================================

sem1_total_subjects = np.random.choice(
    [5, 6, 7, 8],
    N,
    p=[0.15, 0.45, 0.30, 0.10]
)

sem1_sgpa = np.round(
    np.clip(
        np.random.normal(6.8, 1.5, N),
        2.0,
        10.0
    ),
    2
)

sem1_percentage = np.round(
    np.clip(
        sem1_sgpa * 9.5 + np.random.normal(0, 3, N),
        20,
        95
    ),
    2
)

sem1_attendance = np.round(
    np.clip(
        np.random.normal(76, 12, N),
        35,
        100
    ),
    2
)

# Subjects passed based on SGPA
sem1_pass_probability = np.clip(
    sem1_sgpa / 10,
    0.2,
    1
)

sem1_subjects_passed = np.array([
    np.random.binomial(
        total,
        probability
    )
    for total, probability
    in zip(
        sem1_total_subjects,
        sem1_pass_probability
    )
])

sem1_backlogs = (
    sem1_total_subjects -
    sem1_subjects_passed
)

# =====================================================
# SEMESTER 2
# =====================================================

sem2_total_subjects = np.random.choice(
    [5, 6, 7, 8],
    N,
    p=[0.15, 0.45, 0.30, 0.10]
)

sem2_sgpa = np.round(
    np.clip(
        sem1_sgpa +
        np.random.normal(0, 1.0, N),
        2.0,
        10.0
    ),
    2
)

sem2_percentage = np.round(
    np.clip(
        sem2_sgpa * 9.5 +
        np.random.normal(0, 3, N),
        20,
        95
    ),
    2
)

sem2_attendance = np.round(
    np.clip(
        sem1_attendance +
        np.random.normal(0, 7, N),
        35,
        100
    ),
    2
)

sem2_pass_probability = np.clip(
    sem2_sgpa / 10,
    0.2,
    1
)

sem2_subjects_passed = np.array([
    np.random.binomial(
        total,
        probability
    )
    for total, probability
    in zip(
        sem2_total_subjects,
        sem2_pass_probability
    )
])

sem2_backlogs = (
    sem2_total_subjects -
    sem2_subjects_passed
)

# =====================================================
# OTHER INFORMATION
# =====================================================

previous_backlogs = np.random.choice(
    [0, 1, 2, 3, 4],
    N,
    p=[0.60, 0.20, 0.12, 0.06, 0.02]
)

fees_status = np.random.choice(
    ["Yes", "No"],
    N,
    p=[0.90, 0.10]
)

# =====================================================
# CREATE RISK SCORE
# =====================================================

risk_score = (

    # Academic performance
    (10 - sem1_sgpa) * 4

    + (10 - sem2_sgpa) * 5

    # Backlogs
    + sem1_backlogs * 5

    + sem2_backlogs * 7

    + previous_backlogs * 4

    # Attendance
    + np.maximum(
        0,
        75 - sem1_attendance
    ) * 0.15

    + np.maximum(
        0,
        75 - sem2_attendance
    ) * 0.20

    # Fees
    + np.where(
        fees_status == "No",
        8,
        0
    )
)

# Add some randomness
risk_score += np.random.normal(
    0,
    5,
    N
)

# =====================================================
# TARGET
# =====================================================

target = np.where(
    risk_score >= 35,
    "At Risk",
    "Continuing"
)

# =====================================================
# CREATE DATAFRAME
# =====================================================

df = pd.DataFrame({

    "Student_ID": student_id,

    "Age": age,

    "Gender": gender,

    "Course": course,

    "Year": year,

    # Semester 1
    "Sem1_Total_Subjects":
        sem1_total_subjects,

    "Sem1_Subjects_Passed":
        sem1_subjects_passed,

    "Sem1_Backlogs":
        sem1_backlogs,

    "Sem1_SGPA":
        sem1_sgpa,

    "Sem1_Percentage":
        sem1_percentage,

    "Sem1_Attendance":
        sem1_attendance,

    # Semester 2
    "Sem2_Total_Subjects":
        sem2_total_subjects,

    "Sem2_Subjects_Passed":
        sem2_subjects_passed,

    "Sem2_Backlogs":
        sem2_backlogs,

    "Sem2_SGPA":
        sem2_sgpa,

    "Sem2_Percentage":
        sem2_percentage,

    "Sem2_Attendance":
        sem2_attendance,

    # Other
    "Previous_Backlogs":
        previous_backlogs,

    "Fees_Status":
        fees_status,

    # Target
    "Target":
        target
})

# =====================================================
# SAVE DATASET
# =====================================================

os.makedirs(
    "data",
    exist_ok=True
)

file_path = "data/sppu_dropout_data.csv"

df.to_csv(
    file_path,
    index=False
)

# =====================================================
# INFORMATION
# =====================================================

print("=" * 60)
print("SPPU SYNTHETIC DATASET CREATED")
print("=" * 60)

print(
    f"\nTotal Students: {len(df)}"
)

print("\nTarget Distribution:")
print(
    df["Target"].value_counts()
)

print("\nDataset Shape:")
print(
    df.shape
)

print("\nFirst 5 Students:")
print(
    df.head()
)

print(
    f"\nDataset saved to: {file_path}"
)

print(
    "\nIMPORTANT:"
)

print(
    "This is SYNTHETIC/DEMO data."
)

print(
    "It does not represent actual SPPU student records."
)