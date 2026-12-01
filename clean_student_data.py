
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================
# 1. LOAD DATASET
# =====================================

input_file = Path("data/student_data.csv")
output_folder = Path("output")

output_folder.mkdir(exist_ok=True)

df = pd.read_csv(input_file)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

# Keep original dataset for comparison
original_df = df.copy()


# =====================================
# 2. DATA INSPECTION
# =====================================

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())


# =====================================
# 3. STANDARDIZE COLUMN NAMES
# =====================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Remove extra spaces from text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Convert empty strings to missing values
df = df.replace(r"^\s*$", np.nan, regex=True)


# =====================================
# 4. REMOVE DUPLICATE ROWS
# =====================================

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates()

print("\nDuplicate rows removed:", duplicate_count)


# =====================================
# 5. STANDARDIZE TEXT FORMATS
# =====================================

if "gender" in df.columns:

    gender_map = {
        "male": "Male",
        "m": "Male",
        "female": "Female",
        "f": "Female"
    }

    df["gender"] = (
        df["gender"]
        .str.lower()
        .map(gender_map)
        .fillna(df["gender"])
    )


# =====================================
# 6. CONVERT NUMERIC COLUMNS
# =====================================

numeric_columns = [
    "age",
    "marks",
    "attendance",
    "attendance_percentage",
    "semester",
    "fees",
    "salary_package_lpa",
    "linkedin_connections",
    "mock_interview_score",
    "backlogs",
    "extracurricular_score",
    "leadership_score",
    "volunteer_experience",
    "sleep_hours",
    "study_hours_per_day"
]

for col in numeric_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# =====================================
# 7. HANDLE MISSING VALUES
# =====================================

# Fill numeric missing values with median
for col in numeric_columns:

    if col in df.columns:

        median_value = df[col].median()

        if pd.notna(median_value):
            df[col] = df[col].fillna(median_value)


# Fill categorical missing values with mode
categorical_columns = [
    "name",
    "gender",
    "department",
    "course",
    "placement_status"
]

for col in categorical_columns:

    if col in df.columns:

        mode_value = df[col].mode()

        if not mode_value.empty:
            df[col] = df[col].fillna(mode_value[0])


# =====================================
# 8. STRUCTURAL VALIDATION
# =====================================

validation_errors = pd.DataFrame(index=df.index)

# Check missing student ID
if "student_id" in df.columns:

    validation_errors["missing_student_id"] = (
        df["student_id"].isna()
    )

# Check duplicate student ID
if "student_id" in df.columns:

    validation_errors["duplicate_student_id"] = (
        df["student_id"].duplicated(keep=False)
        & df["student_id"].notna()
    )

# Check invalid age
if "age" in df.columns:

    validation_errors["invalid_age"] = (
        (df["age"] < 15) |
        (df["age"] > 100)
    )

# Check invalid marks
if "marks" in df.columns:

    validation_errors["invalid_marks"] = (
        (df["marks"] < 0) |
        (df["marks"] > 100)
    )

# Check invalid attendance
attendance_col = None

if "attendance_percentage" in df.columns:
    attendance_col = "attendance_percentage"
elif "attendance" in df.columns:
    attendance_col = "attendance"

if attendance_col:

    validation_errors["invalid_attendance"] = (
        (df[attendance_col] < 0) |
        (df[attendance_col] > 100)
    )

# Check invalid study hours
if "study_hours_per_day" in df.columns:

    validation_errors["invalid_study_hours"] = (
        (df["study_hours_per_day"] < 0) |
        (df["study_hours_per_day"] > 24)
    )

# Check invalid sleep hours
if "sleep_hours" in df.columns:

    validation_errors["invalid_sleep_hours"] = (
        (df["sleep_hours"] < 0) |
        (df["sleep_hours"] > 24)
    )

# Check invalid salary
if "salary_package_lpa" in df.columns:

    validation_errors["invalid_salary"] = (
        df["salary_package_lpa"] < 0
    )


# =====================================
# 9. IDENTIFY INVALID RECORDS
# =====================================

invalid_rows = validation_errors.any(axis=1)

invalid_data = df[invalid_rows].copy()

valid_data = df[~invalid_rows].copy()

print("\nValid records:", len(valid_data))
print("Invalid records:", len(invalid_data))


# =====================================
# 10. SAVE CLEANED DATA
# =====================================

df.to_csv(
    output_folder / "cleaned_student_data.csv",
    index=False
)

# Save invalid records for manual review
invalid_data.to_csv(
    output_folder / "invalid_records.csv",
    index=False
)


# =====================================
# 11. CREATE VALIDATION REPORT
# =====================================

report = pd.DataFrame({
    "Metric": [
        "Original rows",
        "Original columns",
        "Duplicate rows removed",
        "Rows after cleaning",
        "Valid records",
        "Invalid records"
    ],

    "Value": [
        len(original_df),
        len(original_df.columns),
        duplicate_count,
        len(df),
        len(valid_data),
        len(invalid_data)
    ]
})

report.to_csv(
    output_folder / "validation_report.csv",
    index=False
)


# =====================================
# 12. FINAL OUTPUT
# =====================================

print("\nFinal dataset shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nCleaning completed successfully!")

print("Files saved in the output folder.")
