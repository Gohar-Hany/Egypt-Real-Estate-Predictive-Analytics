import os
import sys
import pandas as pd
import joblib

def predict_single_property(pipeline_path, property_data):
    """
    Loads the trained pipeline and predicts the price for a single raw property dictionary.
    """
    if not os.path.exists(pipeline_path):
        print(f"Error: Pipeline not found at {pipeline_path}")
        return None
        
    print("Loading pipeline...")
    pipeline = joblib.load(pipeline_path)
    
    # Convert single dictionary into a 1-row DataFrame
    df = pd.DataFrame([property_data])
    
    print("\n--- Raw Input Property Details ---")
    for k, v in property_data.items():
        print(f"  {k:15}: {v}")
        
    print("\nRunning prediction through the end-to-end Pipeline...")
    prediction = pipeline.predict(df)[0]
    
    return prediction

def main():
    pipeline_path = "d:\\ML_RealState\\models\\egypt_real_estate_pipeline.joblib"
    
    # Sample raw property listings exactly like the ones found in the Kaggle CSV
    sample_properties = [
        {
            "url": "https://example.com/property1",
            "size": "2,368 sqft / 220 sqm",
            "bedrooms": "4 bedrooms",
            "bathrooms": "4 bathrooms",
            "location": "Karmell, New Zayed City, Sheikh Zayed City, Giza",
            "type": "Villa",
            "payment_method": "Cash",
            "down_payment": "2,100,000 EGP",
            "description": "For sale, a beautiful standalone villa with immediate delivery in Carmel Compound - SODIC - New Zayed. 220 m2 building area. Overlooking green spaces.",
            "available_from": "2-Sep-25"
        },
        {
            "url": "https://example.com/property2",
            "size": "732 sqft / 68 sqm",
            "bedrooms": "1 bedroom + Maid",
            "bathrooms": "1",
            "location": "Swan Lake Gouna, Al Gouna, Hurghada, Red Sea",
            "type": "Chalet",
            "payment_method": "Cash",
            "down_payment": "1,200,000 EGP",
            "description": "OWN A CHALET IN EL GOUNA WITH A PRIME LOCATION, FULL SEA VIEW, AND LUXURIOUS FINISHES.",
            "available_from": "31-Aug-25"
        },
        {
            "url": "https://example.com/property3",
            "size": "1,787 sqft / 166 sqm",
            "bedrooms": "3",
            "bathrooms": "2",
            "location": "Taj City, 5th Settlement Compounds, The 5th Settlement, New Cairo City, Cairo",
            "type": "Apartment",
            "payment_method": "Installments",
            "down_payment": "1,260,000 EGP",
            "description": "Own an apartment in New Cairo with a minimal down payment and installments over 12 years in Taj City Compound.",
            "available_from": "26-Aug-25"
        }
    ]
    
    # Run predictions on the samples
    for i, prop in enumerate(sample_properties, 1):
        print(f"\n================ PROPERTY {i} ================")
        price = predict_single_property(pipeline_path, prop)
        if price is not None:
            print(f"\n>>> PREDICTED VALUE: {price:,.2f} EGP")
            
if __name__ == "__main__":
    main()
