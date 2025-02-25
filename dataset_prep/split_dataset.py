import pandas as pd
import os
import math


input_file = "../loan_data_with_errors.csv" #path to the input file
df = pd.read_csv(input_file)


output_dir = "../split_data" #path to save the split files
if not os.path.exists(output_dir):
    os.makedirs(output_dir)


entries_per_file = 10
num_files = math.ceil(len(df) / entries_per_file)

print(f"Splitting dataset into {num_files} files with {entries_per_file} entries each...")

# Split and save
for i in range(num_files):
    start_idx = i * entries_per_file
    end_idx = min((i + 1) * entries_per_file, len(df))
    
   
    subset = df.iloc[start_idx:end_idx]
    
    
    filename = f"loan_data_part_{str(i+1).zfill(4)}.csv"
    output_path = os.path.join(output_dir, filename)
    
   
    subset.to_csv(output_path, index=False)
    
    
    if (i + 1) % 100 == 0:
        print(f"Created {i + 1} files...")

print(f"\nSplit complete! Files are saved in: {output_dir}")
print(f"Total files created: {num_files}")
print(f"Each file contains {entries_per_file} entries (except possibly the last file)")
print(f"Last file contains {len(df) % entries_per_file or entries_per_file} entries") 