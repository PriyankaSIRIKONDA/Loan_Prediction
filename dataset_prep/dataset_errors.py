import pandas as pd
import numpy as np
import random


df = pd.read_csv("../loan_data_expanded_corrected.csv")


df_with_errors = df.copy()


def get_indices(size, percentage):
    n = int(size * percentage)
    return random.sample(range(size), n)


error_types = random.sample([
    "missing_values",
    "wrong_gender",
    "string_in_numeric",
    "negative_values",
    "wrong_property_area",
    "invalid_loan_term",
    "wrong_loan_id",
    "invalid_dependents",
    "drop_column"
], 7)

print("Selected error types:", error_types)


error_locations = {}


for error_type in error_types:
    if error_type == "missing_values":
        # missing values in Education column
        indices = get_indices(len(df), 0.008)
        df_with_errors.loc[indices, 'Education'] = np.nan
        error_locations["Missing_Education"] = indices

    elif error_type == "wrong_gender":
        # Wrong values for Gender
        indices = get_indices(len(df), 0.005)
        wrong_genders = ['Child', 'Unknown', 'Other', '123', 'N/A']
        df_with_errors.loc[indices, 'Gender'] = [random.choice(wrong_genders) for _ in indices]
        error_locations["Wrong_Gender"] = indices

    elif error_type == "string_in_numeric":
        # Strings in ApplicantIncome
        indices = get_indices(len(df), 0.012)
        wrong_values = ['None', 'unknown', 'pending', 'high', 'low']
        df_with_errors.loc[indices, 'ApplicantIncome'] = [random.choice(wrong_values) for _ in indices]
        error_locations["String_in_ApplicantIncome"] = indices

    elif error_type == "negative_values":
        # Negative values in LoanAmount
        indices = get_indices(len(df), 0.003)
        df_with_errors.loc[indices, 'LoanAmount'] = [-random.randint(1000, 100000) for _ in indices]
        error_locations["Negative_LoanAmount"] = indices

    elif error_type == "wrong_property_area":
        # Wrong values for Property_Area
        indices = get_indices(len(df), 0.006)
        wrong_areas = ['New York', 'London', 'Paris', '12345', 'Unknown Location']
        df_with_errors.loc[indices, 'Property_Area'] = [random.choice(wrong_areas) for _ in indices]
        error_locations["Wrong_Property_Area"] = indices

    elif error_type == "invalid_loan_term":
        # Invalid Loan_Amount_Term, not multiple of 12
        indices = get_indices(len(df), 0.004)
        df_with_errors.loc[indices, 'Loan_Amount_Term'] = [
            random.choice([x for x in range(1, 500) if x % 12 != 0]) 
            for _ in indices
        ]
        error_locations["Invalid_Loan_Term"] = indices

    elif error_type == "wrong_loan_id":
        # Wrong format for Loan_ID
        indices = get_indices(len(df), 0.017)
        wrong_ids = ['LOAN123', '12345', 'ABC-XYZ', 'INVALID_ID', None]
        df_with_errors.loc[indices, 'Loan_ID'] = [random.choice(wrong_ids) for _ in indices]
        error_locations["Wrong_Loan_ID"] = indices

    elif error_type == "invalid_dependents":
        # Invalid values for Dependents
        indices = get_indices(len(df), 0.011)
        wrong_deps = ['-1', '10+', 'Many', 'Unknown', 'None']
        df_with_errors.loc[indices, 'Dependents'] = [random.choice(wrong_deps) for _ in indices]
        error_locations["Invalid_Dependents"] = indices

    elif error_type == "drop_column":
        # Drop Credit_History column
        df_with_errors = df_with_errors.drop('Credit_History', axis=1)
        error_locations["Dropped_Column"] = ["Credit_History"]


total_rows = len(df)
error_summary = {}
for error_name, indices in error_locations.items():
    if isinstance(indices, list):
        error_summary[error_name] = {
            'count': len(indices) if isinstance(indices, list) else indices,
            'percentage': 'N/A (Column dropped)'
        }
    else:
        count = len(indices)
        percentage = (count / total_rows) * 100
        error_summary[error_name] = {
            'count': count,
            'percentage': f"{percentage:.2f}%"
        }

# Save 
output_file = "../loan_data_with_errors.csv"
df_with_errors.to_csv(output_file, index=False)

# Save summary
with open("../error_summary.txt", 'w') as f:
    f.write("Summary of Introduced Errors:\n\n")
    f.write(f"Total dataset size: {total_rows} entries\n\n")
    f.write("Selected error types:\n")
    for error_type in error_types:
        f.write(f"- {error_type}\n")
    f.write("\nError counts and percentages:\n")
    for error_type, stats in error_summary.items():
        if stats['percentage'] == 'N/A (Column dropped)':
            f.write(f"{error_type}: {stats['count']}\n")
        else:
            f.write(f"{error_type}: {stats['count']} entries ({stats['percentage']} of dataset)\n")

print(f"\nDataset with errors saved to {output_file}")
print("\nError Summary:")
print(f"Total dataset size: {total_rows} entries")
for error_type, stats in error_summary.items():
    if stats['percentage'] == 'N/A (Column dropped)':
        print(f"{error_type}: {stats['count']}")
    else:
        print(f"{error_type}: {stats['count']} entries ({stats['percentage']} of dataset)") 