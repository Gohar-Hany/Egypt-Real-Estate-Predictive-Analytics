import os
import glob
import pandas as pd
import kagglehub

def main():
    print("Downloading dataset from Kaggle...")
    try:
        path = kagglehub.dataset_download("saifhany259/egypt-real-estate-listings")
        print(f"Dataset downloaded successfully to: {path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return

    # List all files in the downloaded directory
    files = glob.glob(os.path.join(path, "*"))
    print("\nFiles in the downloaded dataset:")
    for f in files:
        print(f" - {os.path.basename(f)} ({os.path.getsize(f)} bytes)")

    # Read and inspect the first CSV file found
    csv_files = [f for f in files if f.endswith('.csv')]
    if not csv_files:
        print("No CSV files found in the dataset.")
        return

    for csv_file in csv_files:
        print(f"\n--- Inspecting {os.path.basename(csv_file)} ---")
        try:
            df = pd.read_csv(csv_file)
            print(f"Shape: {df.shape}")
            print("\nColumns and Data Types:")
            print(df.dtypes)
            print("\nMissing Values:")
            print(df.isnull().sum())
            print("\nFirst 5 rows:")
            print(df.head())
            print("\nSummary Statistics:")
            print(df.describe(include='all'))
            
            # Save a small sample to workspace for local check if needed
            sample_path = os.path.join(os.getcwd(), f"sample_{os.path.basename(csv_file)}")
            df.head(100).to_csv(sample_path, index=False)
            print(f"\nSaved a 100-row sample to {sample_path}")
            
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")

if __name__ == "__main__":
    main()
