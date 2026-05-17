import os
import json
import re
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
import joblib

app = Flask(__name__, static_folder='../static', static_url_path='')

# Global variables for model and pre-computed stats
PIPELINE = None
STATS = {}

def clean_data_for_stats(df_raw):
    """
    Cleans target variable and extracts simple features for summary stats
    """
    df = df_raw.dropna(subset=['price']).copy()
    df['price_cleaned'] = df['price'].astype(str).str.replace(',', '').str.strip()
    df['price_cleaned'] = pd.to_numeric(df['price_cleaned'], errors='coerce')
    df = df.dropna(subset=['price_cleaned'])
    df = df[(df['price_cleaned'] >= 100000) & (df['price_cleaned'] <= 500000000)]
    
    # Simple regex for size (sqm)
    def parse_size(s):
        if pd.isna(s): return np.nan
        s = str(s).lower()
        match = re.search(r'/\s*([\d,]+)\s*sqm', s)
        if match: return float(match.group(1).replace(',', ''))
        match = re.search(r'(\d+)\s*sqm', s)
        if match: return float(match.group(1))
        match = re.search(r'(\d+)\s*sqft', s)
        if match: return float(match.group(1)) / 10.7639
        return np.nan

    df['size_sqm'] = df['size'].apply(parse_size)
    df = df.dropna(subset=['size_sqm'])
    df['price_per_sqm'] = df['price_cleaned'] / df['size_sqm']
    
    # Extract region
    def get_region(loc):
        if pd.isna(loc): return "Unknown"
        parts = [p.strip() for p in str(loc).split(',')]
        return parts[-1] if len(parts) >= 1 else "Unknown"
        
    df['region'] = df['location'].apply(get_region)
    return df

def generate_stats():
    """
    Generates rich statistics from the dataset for dashboard charts
    """
    global STATS
    print("Generating statistics for dashboard...")
    data_path = "C:\\Users\\Admin\\.cache\\kagglehub\\datasets\\saifhany259\\egypt-real-estate-listings\\versions\\1\\egypt_real_estate_listings.csv"
    
    if not os.path.exists(data_path):
        print(f"Data path not found for stats: {data_path}")
        STATS = {"error": "Dataset not found"}
        return
        
    df_raw = pd.read_csv(data_path)
    df = clean_data_for_stats(df_raw)
    
    # 1. High level summaries
    total_listings = int(df.shape[0])
    avg_price = float(df['price_cleaned'].mean())
    median_price = float(df['price_cleaned'].median())
    avg_size = float(df['size_sqm'].mean())
    avg_price_sqm = float(df['price_per_sqm'].mean())
    
    # 2. Average price and count by Region (Top 8 regions)
    region_stats = df.groupby('region').agg(
        avg_price=('price_cleaned', 'mean'),
        avg_price_sqm=('price_per_sqm', 'mean'),
        count=('price_cleaned', 'count')
    ).reset_index()
    region_stats = region_stats.sort_values(by='count', ascending=False).head(8)
    
    # Convert types for JSON compatibility
    region_data = []
    for _, row in region_stats.iterrows():
        region_data.append({
            "region": str(row['region']),
            "avg_price": float(row['avg_price']),
            "avg_price_sqm": float(row['avg_price_sqm']),
            "count": int(row['count'])
        })
        
    # 3. Average price and count by Property Type
    type_stats = df.groupby('type').agg(
        avg_price=('price_cleaned', 'mean'),
        count=('price_cleaned', 'count')
    ).reset_index()
    type_stats = type_stats.sort_values(by='count', ascending=False).head(8)
    
    type_data = []
    for _, row in type_stats.iterrows():
        type_data.append({
            "type": str(row['type']),
            "avg_price": float(row['avg_price']),
            "count": int(row['count'])
        })
        
    # 4. Payment method counts
    pm_stats = df['payment_method'].value_counts(dropna=False).to_dict()
    pm_data = [{"method": str(k) if not pd.isna(k) else "Unknown", "count": int(v)} for k, v in pm_stats.items()]
    
    # 5. Price bins for histogram
    # We want log-spaced or nicely segmented bins between 500k and 50M
    price_bins = [0, 1000000, 2500000, 5000000, 10000000, 20000000, 50000000, float('inf')]
    bin_labels = ["<1M", "1M-2.5M", "2.5M-5M", "5M-10M", "10M-20M", "20M-50M", ">50M"]
    df['price_bin'] = pd.cut(df['price_cleaned'], bins=price_bins, labels=bin_labels)
    bin_counts = df['price_bin'].value_counts().reindex(bin_labels).to_dict()
    price_distribution = [{"label": k, "count": int(v)} for k, v in bin_counts.items()]
    
    STATS = {
        "summary": {
            "total_listings": total_listings,
            "avg_price": avg_price,
            "median_price": median_price,
            "avg_size": avg_size,
            "avg_price_sqm": avg_price_sqm
        },
        "regions": region_data,
        "types": type_data,
        "payment_methods": pm_data,
        "price_distribution": price_distribution
    }
    print("Dashboard statistics generated successfully!")

# Load model and pre-generate stats
pipeline_path = "d:\\ML_RealState\\models\\egypt_real_estate_pipeline.joblib"
if os.path.exists(pipeline_path):
    print("Loading pre-trained pipeline...")
    PIPELINE = joblib.load(pipeline_path)
else:
    print(f"Warning: Pipeline file not found at {pipeline_path}. Please run train.py first.")

try:
    generate_stats()
except Exception as e:
    print(f"Error generating statistics: {e}")

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/stats', methods=['GET'])
def get_stats():
    return jsonify(STATS)

@app.route('/api/predict', methods=['POST'])
def predict():
    global PIPELINE
    if PIPELINE is None:
        # Try loading again in case it was trained in the background
        if os.path.exists(pipeline_path):
            PIPELINE = joblib.load(pipeline_path)
        else:
            return jsonify({"error": "ML Pipeline model is not loaded. Please ensure training is complete."}), 500
            
    try:
        data = request.json
        print("Received prediction request details:", data)
        
        # Build raw property row matching the pipeline's expected format
        raw_property = {
            "url": "https://www.propertyfinder.eg/en/plp/buy/custom-property",
            "size": f"{int(float(data.get('size_sqm', 100)) * 10.7639)} sqft / {data.get('size_sqm', 100)} sqm",
            "bedrooms": f"{data.get('bedrooms', 3)}",
            "bathrooms": f"{data.get('bathrooms', 2)}",
            "location": f"{data.get('compound', '')}, {data.get('city', '')}, {data.get('region', '')}",
            "type": data.get('type', 'Apartment'),
            "payment_method": data.get('payment_method', 'Cash'),
            "down_payment": f"{data.get('down_payment', '0')} EGP",
            "description": data.get('description', 'Fully finished property with amazing views.'),
            "available_from": "Ready to move"
        }
        
        # Format bedrooms if maid room is selected
        if data.get('has_maid_room') == 1:
            raw_property["bedrooms"] = f"{data.get('bedrooms', 3)}+ Maid"
            
        # Run prediction
        df = pd.DataFrame([raw_property])
        pred = PIPELINE.predict(df)[0]
        pred_clipped = float(np.clip(pred, 100000, None))
        
        return jsonify({
            "success": True,
            "predicted_price": pred_clipped,
            "formatted_price": f"{pred_clipped:,.0f} EGP",
            "price_per_sqm": pred_clipped / float(data.get('size_sqm', 100))
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == '__main__':
    # Running on local development server
    app.run(host='127.0.0.1', port=5000, debug=True)
