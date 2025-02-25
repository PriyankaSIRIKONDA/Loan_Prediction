import pandas as pd
import numpy as np
from random import choice, randint
import os

print("Starting script...")


file_path = "../loan_data_1.csv"
if not os.path.exists(file_path):
    print(f"Error: Input file not found at {file_path}")
    exit()

try:
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    print(f"Dataset loaded successfully with {len(df)} rows")
    current_rows = df.shape[0]
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()


target_rows = 80000
print(f"Target rows: {target_rows}")
print(f"Rows needed: {target_rows - current_rows}")

if current_rows >= target_rows:
    print("Current rows exceed target, copying dataset...")
    expanded_df = df.copy()
else:
    print("Generating new rows...")
    rows_needed = target_rows - current_rows
    new_rows = []
    existing_loan_ids = set(df['Loan_ID'].values)

    numerical_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
    stats = {col: {
        'mean': df[col].astype(float).mean(),
        'std': df[col].astype(float).std(),
        'min': df[col].astype(float).min(),
        'max': df[col].astype(float).max()
    } for col in numerical_cols}

    
    attempts = 0
    last_progress = 0
    print("\nStarting row generation...")
    while len(new_rows) < rows_needed and attempts < rows_needed * 2:
        attempts += 1
        
       
        current_progress = (len(new_rows) / rows_needed) * 100
        if int(current_progress) > last_progress and int(current_progress) % 5 == 0:
            print(f"Progress: {int(current_progress)}% complete. Generated {len(new_rows)} of {rows_needed} rows")
            last_progress = int(current_progress)
        
        try:
            base_rows = df.sample(n=min(3, len(df)))
            sampled_row = base_rows.iloc[0].copy()

            
            for col in ["Gender", "Dependents", "Education", "Property_Area"]:
                value_counts = df[col].value_counts(normalize=True)
                sampled_row[col] = np.random.choice(value_counts.index, p=value_counts.values)

           
            for col in numerical_cols:
                if not pd.isna(sampled_row[col]):
                    mean = float(stats[col]['mean'])
                    std = float(stats[col]['std'])
                    min_val = float(stats[col]['min'])
                    max_val = float(stats[col]['max'])
                    
                    new_value = np.random.normal(mean, std)
                    new_value = max(min_val, min(max_val, new_value))
                    
                    if col in ["ApplicantIncome", "CoapplicantIncome"]:
                        sampled_row[col] = max(0, int(round(new_value)))  
                    elif col == "LoanAmount":
                        sampled_row[col] = max(0, int(round(new_value / 1000) * 1000))
                    else:  
                        sampled_row[col] = max(12, int(round(new_value / 12) * 12))  

            
            for col in ["Married", "Self_Employed", "Credit_History", "Loan_Status"]:
                if not pd.isna(sampled_row[col]):
                    
                    current_values = df[col].map({1: 'Y', 0: 'N', True: 'Y', False: 'N', 'Y': 'Y', 'N': 'N'})
                    prob_true = (current_values == 'Y').mean()
                    sampled_row[col] = 'Y' if np.random.random() < prob_true else 'N'

            
            while True:
                new_loan_id = f"LP{randint(100000, 999999)}"
                if new_loan_id not in existing_loan_ids:
                    sampled_row["Loan_ID"] = new_loan_id
                    existing_loan_ids.add(new_loan_id)
                    break

            # checker
            is_unique = True
            for existing_row in new_rows:
                similarity = sum(sampled_row[col] == existing_row[col] 
                               for col in df.columns if col != "Loan_ID")
                if similarity > len(df.columns) * 0.9:  # If 90% similar, consider as duplicate
                    is_unique = False
                    break

            if is_unique:
                new_rows.append(sampled_row)
                if len(new_rows) % 100 == 0:  
                    print(f"Generated {len(new_rows)} rows. {rows_needed - len(new_rows)} remaining...")

        except Exception as e:
            print(f"Warning: Skipped row generation due to error: {e}")
            continue

    print(f"\nRow generation complete. Generated {len(new_rows)} new rows after {attempts} attempts")
    print("Creating final dataset...")

   
    new_rows_df = pd.DataFrame(new_rows)

    
    expanded_df = pd.concat([df, new_rows_df], ignore_index=True)


for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]:
    expanded_df[col] = pd.to_numeric(expanded_df[col], errors='coerce').fillna(0).astype(int)


for col in ["Married", "Self_Employed", "Credit_History", "Loan_Status"]:
    expanded_df[col] = expanded_df[col].map({1: 'Y', 0: 'N', True: 'Y', False: 'N', 'Y': 'Y', 'N': 'N'}).fillna('N')

if "Unnamed: 0" in expanded_df.columns:
    expanded_df["Unnamed: 0"] = range(len(expanded_df))

# Save
output_file = "../loan_data_expanded.csv"
expanded_df.to_csv(output_file, index=False)

print(f"Dataset expanded to {expanded_df.shape[0]} rows and saved to {output_file}")
print(f"Number of unique entries: {expanded_df.drop_duplicates().shape[0]}")
