import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class PropertyFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    A custom scikit-learn transformer that cleans and extracts features from the raw Egypt Real Estate dataset.
    It takes the raw pandas DataFrame as input and outputs a DataFrame with cleaned numerical and categorical features.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def _parse_size(self, size_str):
        if pd.isna(size_str):
            return np.nan
        size_str = str(size_str).lower().replace(',', '')
        # Try to find sqm first
        sqm_match = re.search(r'(\d+)\s*sqm', size_str)
        if sqm_match:
            return float(sqm_match.group(1))
        # Try to find sqft
        sqft_match = re.search(r'(\d+)\s*sqft', size_str)
        if sqft_match:
            return float(sqft_match.group(1)) / 10.7639
        # Try to find any number
        num_match = re.search(r'(\d+)', size_str)
        if num_match:
            return float(num_match.group(1))
        return np.nan

    def _parse_bedrooms(self, bed_str):
        if pd.isna(bed_str):
            return np.nan, 0, 0
        bed_str = str(bed_str).lower()
        has_maid = 1 if 'maid' in bed_str else 0
        is_studio = 1 if 'studio' in bed_str else 0
        if is_studio:
            beds = 0.0
        else:
            digits = re.findall(r'\d+', bed_str)
            if digits:
                beds = float(digits[0])
            else:
                beds = np.nan
        return beds, has_maid, is_studio

    def _parse_bathrooms(self, bath_str):
        if pd.isna(bath_str):
            return np.nan
        bath_str = str(bath_str).lower()
        if 'none' in bath_str:
            return 0.0
        digits = re.findall(r'\d+', bath_str)
        if digits:
            return float(digits[0])
        return np.nan

    def _parse_down_payment(self, dp_str):
        if pd.isna(dp_str):
            return 0.0, 0
        dp_str = str(dp_str).lower().replace(',', '').replace('egp', '').strip()
        try:
            return float(dp_str), 1
        except:
            return 0.0, 0

    def _extract_location_features(self, location_str):
        if pd.isna(location_str):
            return "Unknown", "Unknown"
        parts = [p.strip() for p in str(location_str).split(',')]
        if not parts or len(parts) == 0:
            return "Unknown", "Unknown"
        
        region = parts[-1]
        city = parts[-2] if len(parts) >= 2 else region
        return region, city

    def transform(self, X):
        # Avoid modifying the original DataFrame
        X_out = pd.DataFrame(index=X.index)

        # 1. Parse Size
        X_out['size_sqm'] = X['size'].apply(self._parse_size)

        # 2. Parse Bedrooms
        bed_info = X['bedrooms'].apply(self._parse_bedrooms)
        X_out['bedrooms_count'] = [info[0] for info in bed_info]
        X_out['has_maid_room'] = [info[1] for info in bed_info]
        X_out['is_studio'] = [info[2] for info in bed_info]

        # 3. Parse Bathrooms
        X_out['bathrooms_count'] = X['bathrooms'].apply(self._parse_bathrooms)

        # 4. Parse Down Payment
        dp_info = X['down_payment'].apply(self._parse_down_payment)
        X_out['down_payment_cleaned'] = [info[0] for info in dp_info]
        X_out['has_down_payment'] = [info[1] for info in dp_info]

        # 5. Extract Location
        loc_info = X['location'].apply(self._extract_location_features)
        X_out['region'] = [info[0] for info in loc_info]
        X_out['city'] = [info[1] for info in loc_info]

        # 6. Include description length (useful text feature)
        X_out['desc_length'] = X['description'].fillna('').apply(lambda x: len(str(x)))
        # Features for key keywords in description
        X_out['desc_finished'] = X['description'].fillna('').apply(lambda x: 1 if any(kw in str(x).lower() for kw in ['finish', 'lux', 'تشطيب']) else 0)
        X_out['desc_pool'] = X['description'].fillna('').apply(lambda x: 1 if any(kw in str(x).lower() for kw in ['pool', 'حمام سباحة', 'مسبح']) else 0)
        X_out['desc_sea_view'] = X['description'].fillna('').apply(lambda x: 1 if any(kw in str(x).lower() for kw in ['sea view', 'bahr', 'بحر', 'رؤية بحر']) else 0)

        # 7. Direct categorical transfers
        X_out['type'] = X['type'].fillna('Unknown').astype(str)
        X_out['payment_method'] = X['payment_method'].fillna('Unknown').astype(str)

        return X_out
