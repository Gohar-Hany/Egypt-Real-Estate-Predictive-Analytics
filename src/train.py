import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Import pipeline helpers
from pipeline import create_ml_pipeline

def clean_target(df):
    """
    Cleans the target variable 'price'. Drops rows with missing prices,
    removes commas, and converts to float.
    """
    print(f"Initial raw rows: {df.shape[0]}")
    # Drop rows where price is null
    df_clean = df.dropna(subset=['price']).copy()
    print(f"Rows after dropping missing prices: {df_clean.shape[0]}")
    
    # Parse price to numeric
    df_clean['price_cleaned'] = df_clean['price'].astype(str).str.replace(',', '').str.strip()
    df_clean['price_cleaned'] = pd.to_numeric(df_clean['price_cleaned'], errors='coerce')
    
    # Drop rows with null or invalid cleaned prices
    df_clean = df_clean.dropna(subset=['price_cleaned'])
    
    # Filter out extreme anomalies (e.g., properties listed below 100,000 EGP or above 500,000,000 EGP)
    # This helps remove rental prices or typos in data entry
    df_clean = df_clean[(df_clean['price_cleaned'] >= 100000) & (df_clean['price_cleaned'] <= 500000000)]
    print(f"Rows after filtering price anomalies (100k - 500M EGP): {df_clean.shape[0]}")
    
    return df_clean

def calculate_mape(y_true, y_pred):
    """Calculates Mean Absolute Percentage Error (MAPE)"""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def main():
    # 1. Paths and setup
    data_path = "C:\\Users\\Admin\\.cache\\kagglehub\\datasets\\saifhany259\\egypt-real-estate-listings\\versions\\1\\egypt_real_estate_listings.csv"
    output_dir = "d:\\ML_RealState\\models"
    assets_dir = "d:\\ML_RealState\\assets"
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(assets_dir, exist_ok=True)
    
    # 2. Load and clean data
    print("Loading data...")
    if not os.path.exists(data_path):
        print(f"Data file not found at: {data_path}")
        return
        
    df_raw = pd.read_csv(data_path)
    df = clean_target(df_raw)
    
    # 3. Train-Test Split
    X = df.drop(columns=['price', 'price_cleaned'])
    y = df['price_cleaned']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # 4. Define pipeline with TransformedTargetRegressor
    print("\nBuilding and training the Machine Learning Pipeline...")
    
    # Wrap the HistGradientBoostingRegressor in TransformedTargetRegressor to train on log-scale
    base_regressor = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.07,
        max_depth=9,
        min_samples_leaf=15,
        l2_regularization=0.1,
        random_state=42
    )
    
    log_regressor = TransformedTargetRegressor(
        regressor=base_regressor,
        func=np.log1p,
        inverse_func=np.expm1
    )
    
    pipeline = create_ml_pipeline(regressor=log_regressor)
    
    # Fit the pipeline on raw training data!
    pipeline.fit(X_train, y_train)
    print("Pipeline fitting complete!")
    
    # 5. Evaluate the model
    print("\nEvaluating model on Test Set...")
    y_pred = pipeline.predict(X_test)
    
    # Clip predictions to prevent negative prices (though log1p regressor should keep them positive)
    y_pred = np.clip(y_pred, 100000, None)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = calculate_mape(y_test, y_pred)
    
    metrics = {
        "r2_score": r2,
        "mean_absolute_error": mae,
        "root_mean_squared_error": rmse,
        "mean_absolute_percentage_error": mape
    }
    
    print("\n--- Model Metrics ---")
    print(f"R2 Score: {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:,.2f} EGP")
    print(f"Root Mean Squared Error (RMSE): {rmse:,.2f} EGP")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    
    # Save metrics to JSON
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to: {os.path.join(output_dir, 'metrics.json')}")
    
    # 6. Save diagnostic plots
    print("\nGenerating evaluation plots...")
    sns.set_theme(style="whitegrid")
    
    # Plot 1: Actual vs Predicted
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test / 1e6, y=y_pred / 1e6, alpha=0.4, color="#10b981")
    # Draw reference line
    max_val = max(y_test.max(), y_pred.max()) / 1e6
    plt.plot([0, max_val], [0, max_val], color='#ef4444', linestyle='--', lw=2)
    plt.title("Actual vs. Predicted Real Estate Prices in Egypt", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Actual Price (Million EGP)", fontsize=12)
    plt.ylabel("Predicted Price (Million EGP)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close()
    
    # Plot 2: Residual distribution (relative percentage error)
    plt.figure(figsize=(10, 6))
    residuals_pct = ((y_pred - y_test) / y_test) * 100
    sns.histplot(residuals_pct, bins=50, kde=True, color="#3b82f6")
    plt.axvline(0, color='#ef4444', linestyle='--', lw=2)
    plt.title("Distribution of Relative Price Errors (Residuals %)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Percentage Error ((Predicted - Actual) / Actual) * 100", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xlim(-100, 100)  # limit view to +/- 100% for readability
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, "residuals_distribution.png"), dpi=150)
    plt.close()
    
    print(f"Saved plots to: {assets_dir}")
    
    # 7. Save pipeline using joblib
    model_path = os.path.join(output_dir, "egypt_real_estate_pipeline.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Successfully saved trained end-to-end pipeline to: {model_path}")

if __name__ == "__main__":
    main()
