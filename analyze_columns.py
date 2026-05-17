import os
import pandas as pd
import glob
import re

def main():
    path = "C:\\Users\\Admin\\.cache\\kagglehub\\datasets\\saifhany259\\egypt-real-estate-listings\\versions\\1"
    csv_file = os.path.join(path, "egypt_real_estate_listings.csv")
    
    if not os.path.exists(csv_file):
        print(f"File not found: {csv_file}")
        return

    df = pd.read_csv(csv_file)
    print(f"Dataset Shape: {df.shape}")
    
    # 1. Inspect price column (Target)
    print("\n--- Price Column Analysis ---")
    print(f"Nulls: {df['price'].isnull().sum()}")
    non_null_prices = df['price'].dropna().astype(str)
    print(f"Sample raw prices: {list(non_null_prices.head(10))}")
    # Check if prices contain non-numeric characters other than comma
    non_numeric_chars = set(re.sub(r'[0-9,\.]', '', ''.join(non_null_prices.head(100))))
    print(f"Special characters in price: {non_numeric_chars}")

    # 2. Inspect size column
    print("\n--- Size Column Analysis ---")
    print(f"Nulls: {df['size'].isnull().sum()}")
    non_null_sizes = df['size'].dropna().astype(str)
    print(f"Sample raw sizes: {list(non_null_sizes.head(10))}")
    # Regex test to extract sqm
    sqm_matches = []
    for s in non_null_sizes.head(10):
        match = re.search(r'/\s*([\d,]+)\s*sqm', s)
        if match:
            sqm_matches.append(match.group(1))
        else:
            sqm_matches.append(None)
    print(f"Sample extracted sqm: {sqm_matches}")

    # 3. Inspect bedrooms column
    print("\n--- Bedrooms Column Analysis ---")
    print(f"Nulls: {df['bedrooms'].isnull().sum()}")
    print("Unique values in bedrooms:")
    print(df['bedrooms'].value_counts(dropna=False))

    # 4. Inspect bathrooms column
    print("\n--- Bathrooms Column Analysis ---")
    print(f"Nulls: {df['bathrooms'].isnull().sum()}")
    print("Unique values in bathrooms:")
    print(df['bathrooms'].value_counts(dropna=False))

    # 5. Inspect type column
    print("\n--- Type Column Analysis ---")
    print(f"Nulls: {df['type'].isnull().sum()}")
    print("Unique values in type:")
    print(df['type'].value_counts(dropna=False))

    # 6. Inspect location column
    print("\n--- Location Column Analysis ---")
    print(f"Nulls: {df['location'].isnull().sum()}")
    print(f"Unique location strings count: {df['location'].nunique()}")
    print("Sample raw locations:")
    print(list(df['location'].dropna().head(10)))
    # Inspect how many split parts they have
    split_lengths = df['location'].dropna().apply(lambda x: len(str(x).split(',')))
    print("Distribution of split parts in location (e.g. Compound, Neighborhood, City, Governorate):")
    print(split_lengths.value_counts())

    # 7. Inspect payment_method column
    print("\n--- Payment Method Column Analysis ---")
    print(f"Nulls: {df['payment_method'].isnull().sum()}")
    print("Unique values in payment_method:")
    print(df['payment_method'].value_counts(dropna=False))

    # 8. Inspect down_payment column
    print("\n--- Down Payment Column Analysis ---")
    print(f"Nulls: {df['down_payment'].isnull().sum()}")
    non_null_dp = df['down_payment'].dropna().astype(str)
    print(f"Sample raw down payments: {list(non_null_dp.head(10))}")

if __name__ == "__main__":
    main()
