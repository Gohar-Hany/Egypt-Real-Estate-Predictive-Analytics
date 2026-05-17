from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from preprocessing import PropertyFeatureExtractor

def get_preprocessing_pipeline():
    """
    Creates and returns the preprocessing part of the pipeline (excluding the final model).
    This handles feature extraction, numerical imputation/scaling, and categorical encoding.
    """
    numerical_cols = [
        'size_sqm', 
        'bedrooms_count', 
        'bathrooms_count', 
        'down_payment_cleaned', 
        'desc_length'
    ]
    
    binary_cols = [
        'has_maid_room', 
        'is_studio', 
        'has_down_payment', 
        'desc_finished', 
        'desc_pool', 
        'desc_sea_view'
    ]
    
    categorical_cols = [
        'region', 
        'city', 
        'type', 
        'payment_method'
    ]

    # Preprocessing for numerical data
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Preprocessing for binary/indicator data (just in case there are missing values)
    binary_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value=0))
    ])

    # Preprocessing for categorical data
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Bundle preprocessing for all columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('bin', binary_transformer, binary_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    # Combine Custom Extractor and standard Preprocessor
    full_preprocessor = Pipeline(steps=[
        ('extractor', PropertyFeatureExtractor()),
        ('preprocessor', preprocessor)
    ])

    return full_preprocessor

def create_ml_pipeline(regressor=None):
    """
    Creates a full end-to-end Machine Learning Pipeline.
    If no regressor is provided, defaults to HistGradientBoostingRegressor which is fast, robust to outliers,
    and supports complex non-linear relationships.
    """
    if regressor is None:
        # High performance gradient boosting, works great with dense/sparse matrices and is extremely fast.
        regressor = HistGradientBoostingRegressor(
            max_iter=200, 
            learning_rate=0.08, 
            max_depth=8, 
            random_state=42
        )
        
    preprocessor_pipeline = get_preprocessing_pipeline()
    
    full_pipeline = Pipeline(steps=[
        ('preprocessing', preprocessor_pipeline),
        ('model', regressor)
    ])
    
    return full_pipeline
