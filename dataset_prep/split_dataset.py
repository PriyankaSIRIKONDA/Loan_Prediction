import pandas as pd
import os
import math
import argparse

def split_dataset(input_file, output_dir, entries_per_file=10):
    # Read the input file
    df = pd.read_csv(input_file)

    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Calculate number of files
    num_files = math.ceil(len(df) / entries_per_file)

    print(f"Splitting dataset into {num_files} files with {entries_per_file} entries each...")

    # Split and save
    for i in range(num_files):
        start_idx = i * entries_per_file
        end_idx = min((i + 1) * entries_per_file, len(df))
        
        # Get subset
        subset = df.iloc[start_idx:end_idx]
        
        # Create filename with zero padding
        filename = f"loan_data_part_{str(i+1).zfill(4)}.csv"
        output_path = os.path.join(output_dir, filename)
        
        # Save to CSV
        subset.to_csv(output_path, index=False)
        
        # Print progress
        if (i + 1) % 100 == 0:
            print(f"Created {i + 1} files...")

    print(f"\nSplit complete! Files are saved in: {output_dir}")
    print(f"Total files created: {num_files}")
    print(f"Each file contains {entries_per_file} entries (except possibly the last file)")
    print(f"Last file contains {len(df) % entries_per_file or entries_per_file} entries")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Split a dataset into multiple files')
    parser.add_argument('--input_file', type=str, default="./loan_data_test.csv",
                        help='Path to input CSV file')
    parser.add_argument('--output_dir', type=str, default="./raw_data",
                        help='Directory to save split files')
    parser.add_argument('--entries_per_file', type=int, default=10,
                        help='Number of entries per file')
    
    args = parser.parse_args()
    
    split_dataset(args.input_file, args.output_dir, args.entries_per_file) 