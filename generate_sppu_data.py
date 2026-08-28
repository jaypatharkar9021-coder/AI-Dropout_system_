import os
import numpy as np
import pandas as pd

# ============================================================
# SPPU SYNTHETIC STUDENT DATASET GENERATOR
# ============================================================

np.random.seed(42)

ROWS = 2000

os.makedirs("data", exist_ok=True)

print("=" * 60)
print("SPPU STUDENT DATASET GENERATOR")
print("=" * 60)

# ============================================================
# BASIC INFORMATION
# ============================================================

student_ids = [
    f"SPPU{str(i).zfill(4)}"
    for i in range(1, ROWS + 1)
]

age = np.random.randint(
    18, 26, ROWS
)

gender = np.random.choice(
    ["Male", "Female"],
    ROWS,
    p=[0.55, 0.45]
)

course = np.random.choice(
    ["BCA", "BBA", "BCS", "B.Com", "BA", "B.Sc"],
    ROWS
)

year = np.random.choice(
    [1, 2, 3],
    ROWS,
    p=[0.40, 0.35, 0.25]
)

# ============================================================
# SEMESTER 1
# ============================================================

sem1_total_subjects = np.random.choice(
    [5, 6, 7, 8],
    ROWS
)

# Base academic ability
academic_ability = np.random.normal(
    0, 1, ROWS
)

sem1_sgpa = (
    6.8
    + academic_ability * 1.25
    + np.random.normal(0, 0.7, ROWS)
)

sem1_sgpa = np.clip(
    sem1_sgpa,
    3.5,
    10.0
)

sem1_percentage = (
    sem1_sgpa * 9.0
    + np.random.normal(0, 3, ROWS)
)

sem1_percentage = np.clip(
    sem1_percentage,
    30,
    95
)

sem1_backlogs = np.clip(
    np.round(
        (7.0 - sem1_sgpa) * 0.7
        + np.random.normal(0, 1, ROWS)
    ),
    0,
    sem1_total_subjects
).astype(int)

sem1_subjects_passed = (
    sem1_total_subjects
    - sem1_backlogs
)

sem1_attendance = (
    78
    + academic_ability * 7
    + np.random.normal(0, 8, ROWS)
)

sem1_attendance = np.clip(
    sem1_attendance,
    45,
    98
)

# ============================================================
# SEMESTER 2
# ============================================================

sem2_total_subjects = np.random.choice(
    [5, 6, 7, 8],
    ROWS
)

sem2_sgpa = (
    sem1_sgpa
    + np.random.normal(0, 0.75, ROWS)
)

sem2_sgpa = np.clip(
    sem2_sgpa,
    3.0,
    10.0
)

sem2_percentage = (
    sem2_sgpa * 9.0
    + np.random.normal(0, 3, ROWS)
)

sem2_percentage = np.clip(
    sem2_percentage,
    30,
    95
)

sem2_backlogs = np.clip(
    np.round(
        (7.0 - sem2_sgpa) * 0.75
        + np.random.normal(0, 1, ROWS)
    ),
    0,
    sem2_total_subjects
).astype(int)

sem2_subjects_passed = (
    sem2_total_subjects
    - sem2_backlogs
)

sem2_attendance = (
    sem1_attendance
    + np.random.normal(0, 5, ROWS)
)

sem2_attendance = np.clip(
    sem2_attendance,
    40,
    98
)

# ============================================================
# PREVIOUS ACADEMIC HISTORY
# ============================================================

previous_backlogs = np.clip(
    np.round(
        (7.0 - sem1_sgpa) * 0.6
        + np.random.normal(0, 0.8, ROWS)
    ),
    0,
    5
).astype(int)

# ============================================================
# FEES
# ============================================================

fees_status = np.random.choice(
    ["Paid", "Pending"],
    ROWS,
    p=[0.88, 0.12]
)

# ============================================================
# RISK SCORE
# ============================================================

risk_score = np.zeros(ROWS)

# SGPA
risk_score += np.where(
    sem1_sgpa < 5,
    3.0,
    np.where(
        sem1_sgpa < 6.5,
        1.5,
        np.where(
            sem1_sgpa < 7.5,
            0.5,
            0
        )
    )
)

risk_score += np.where(
    sem2_sgpa < 5,
    3.5,
    np.where(
        sem2_sgpa < 6.5,
        2.0,
        np.where(
            sem2_sgpa < 7.5,
            0.5,
            0
        )
    )
)

# Percentage
risk_score += np.where(
    sem1_percentage < 50,
    1.5,
    np.where(
        sem1_percentage < 60,
        0.8,
        0
    )
)

risk_score += np.where(
    sem2_percentage < 50,
    1.5,
    np.where(
        sem2_percentage < 60,
        0.8,
        0
    )
)

# Backlogs
risk_score += (
    sem1_backlogs * 0.7
)

risk_score += (
    sem2_backlogs * 0.9
)

risk_score += (
    previous_backlogs * 0.4
)

# Attendance
risk_score += np.where(
    sem1_attendance < 60,
    1.5,
    np.where(
        sem1_attendance < 70,
        0.7,
        0
    )
)

risk_score += np.where(
    sem2_attendance < 60,
    1.5,
    np.where(
        sem2_attendance < 70,
        0.7,
        0
    )
)

# Fees
risk_score += np.where(
    fees_status == "Pending",
    0.6,
    0
)

# ============================================================
# SMALL RANDOM NOISE
# ============================================================

risk_score += np.random.normal(
    0,
    0.35,
    ROWS
)

# ============================================================
# TARGET
# ============================================================

target = np.where(
    risk_score >= 3.8,
    "At Risk",
    "Continuing"
)

# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({

    "Student_ID":
        student_ids,

    "Age":
        age,

    "Gender":
        gender,

    "Course":
        course,

    "Year":
        year,

    "Sem1_Total_Subjects":
        sem1_total_subjects,

    "Sem1_Subjects_Passed":
        sem1_subjects_passed,

    "Sem1_Backlogs":
        sem1_backlogs,

    "Sem1_SGPA":
        np.round(
            sem1_sgpa,
            2
        ),

    "Sem1_Percentage":
        np.round(
            sem1_percentage,
            2
        ),

    "Sem1_Attendance":
        np.round(
            sem1_attendance,
            2
        ),

    "Sem2_Total_Subjects":
        sem2_total_subjects,

    "Sem2_Subjects_Passed":
        sem2_subjects_passed,

    "Sem2_Backlogs":
        sem2_backlogs,

    "Sem2_SGPA":
        np.round(
            sem2_sgpa,
            2
        ),

    "Sem2_Percentage":
        np.round(
            sem2_percentage,
            2
        ),

    "Sem2_Attendance":
        np.round(
            sem2_attendance,
            2
        ),

    "Previous_Backlogs":
        previous_backlogs,

    "Fees_Status":
        fees_status,

    "Target":
        target
})

# ============================================================
# SAVE
# ============================================================

output_path = (
    "data/sppu_dropout_data.csv"
)

df.to_csv(
    output_path,
    index=False
)

# ============================================================
# DISPLAY INFORMATION
# ============================================================

print("\nDataset created successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nTarget Distribution:")
print(df["Target"].value_counts())

print("\nAverage Academic Performance:")

print(
    "\nSemester 1 SGPA:",
    round(
        df["Sem1_SGPA"].mean(),
        2
    )
)

print(
    "Semester 2 SGPA:",
    round(
        df["Sem2_SGPA"].mean(),
        2
    )
)

print(
    "\nAverage Attendance:"
)

print(
    "Semester 1:",
    round(
        df["Sem1_Attendance"].mean(),
        2
    )
)

print(
    "Semester 2:",
    round(
        df["Sem2_Attendance"].mean(),
        2
    )
)

print("\nSaved to:")
print(output_path)

print("=" * 60)