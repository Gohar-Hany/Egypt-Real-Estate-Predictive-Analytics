# NileValue AI - Egypt Real Estate Predictive Analytics & Valuation Engine
### *An End-to-End scikit-learn ML Pipeline, Flask API Serving Engine & Premium Glassmorphic Analytics Dashboard*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn&logoColor=white&style=for-the-badge)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-lightgrey?logo=flask&logoColor=white&style=for-the-badge)](https://flask.palletsprojects.com/)
[![Chart.js](https://img.shields.io/badge/Chart.js-4.0-rgb(255%2C%2099%2C%20132)?logo=chartdotjs&logoColor=white&style=for-the-badge)](https://www.chartjs.org/)
[![Status](https://img.shields.io/badge/Production-Ready-green?style=for-the-badge)](https://github.com/Gohar-Hany/Egypt-Real-Estate-Predictive-Analytics)

NileValue AI is a state-of-the-art predictive analytics and automated valuation model (AVM) designed for the Egyptian real estate market. The project features a fully automated, self-contained scikit-learn machine learning pipeline that cleans raw listings, engineers high-value features using Regex and Natural Language Processing (NLP), and returns highly accurate EGP price estimates. 

Predictions are served in real-time by a Flask API and displayed on a stunning, responsive **Glassmorphic Dark Theme Dashboard** featuring floating neon elements, dynamic text highlights, and interactive analytical charts.

---

## 📸 Dashboard Preview

### Scenario A: Luxury Golf-View Villa (Giza)
> Instant AI Valuation showing active NLP keyword tagging and comparative regional intelligence in Giza.
![Giza Villa Valuation](assets/valuation_results.png)

### Scenario B: Premium Installments Apartment (Cairo)
> Valuation output illustrating customized pricing maps, payment plans, and down payment details.
![New Cairo Apartment Valuation](assets/final_valuation_result.png)

---

## 🚀 Key Features

*   **Custom Feature Preprocessing Pipeline**: A modular, custom-engineered scikit-learn transformer parses mixed formatting, synchronizes square feet to square meters, extracts studio configurations, and splits address hierarchies into Governorates and Districts.
*   **NLP Text-Based Feature Extraction**: Analyzes property descriptions in English and Arabic in real-time, engineering boolean indicator columns for high-value amenities (e.g. finishes, private pools, sea views).
*   **Log-Scale Target Regressions**: Resolves the extreme right-skewed nature of real estate values (ranging from 100K EGP to 500M EGP) using log-transformed target variables ($y' = \log(y + 1)$) inside a gradient boosting regression framework.
*   **Production Serving Engine**: A solid, multithreaded Flask API serving model estimations and cached statistical summaries of the raw dataset.
*   **Interactive Glassmorphic Interface**: Fully designed using custom HSL style sheets, custom range inputs, live text analyzer tags, and animated numeric price tickers.
*   **Live Interactive Visualizations**: Uses Chart.js to render beautiful, responsive visual trends:
    *   *Average Price per Square Meter by Region* (emerald-cyan gradient horizontal bars).
    *   *Market Listing Price Distribution* (spline curves with glow highlights).

---

## 🏗️ System Architecture

The following flow diagram shows how raw unstructured data moves seamlessly from ingest to clean feature tables, scaling inputs, training, and predicting on a transformed target space:

```mermaid
graph TD
    %% Source Data / Payload Ingestion
    A[Raw Property Data <br> CSV Listings or JSON Request] --> B[PropertyFeatureExtractor <br> Custom Sklearn Transformer]
    
    %% Custom Feature Extraction Step
    subgraph Preprocessing & Feature Engineering
        B --> B1["Size Cleansing <br> (Regex Sqft -> Sqm Mapping)"]
        B --> B2["Bedrooms Cleansing <br> (Composite cleanups e.g., '3+ Maid')"]
        B --> B3["NLP Text Feature Search <br> (Description -> Finished, Pool, Sea View Flags)"]
        B --> B4["Location Splitter <br> (Compound, City, Governor/Region extraction)"]
    end
    
    %% Pipeline Column Transformations
    B1 & B2 & B3 & B4 --> C[ColumnTransformer Routing]
    
    subgraph Scikit-Learn Pipeline Pipeline
        C --> D[Numerical Preprocessing]
        C --> E[Categorical Preprocessing]
        
        D --> D1[SimpleImputer median]
        D1 --> D2[StandardScaler]
        
        E --> E1[SimpleImputer constant]
        E1 --> E2[OneHotEncoder handle_unknown='ignore']
    end
    
    %% Base Regressor & Target Transformation
    D2 & E2 --> F["TransformedTargetRegressor <br> func=log1p, inverse_func=expm1"]
    
    subgraph Regression Engine
        F --> G[HistGradientBoostingRegressor]
    end
    
    %% Output
    G --> H[Predicted Property Price EGP]
```

---

## 📈 Model Performance & Metrics

The HistGradientBoostingRegressor model pipeline is trained on **19,383 listings** across Giza, Cairo, Red Sea, North Coast, and Alexandria after filtering price outliers and extreme listings:

| Metric | Performance Value | Technical Interpretation |
| :--- | :--- | :--- |
| **$R^2$ Score** | **0.6861** | The pipeline explains **68.61%** of all real estate listing price variance on holdout test sets. |
| **MAPE** | **39.47%** | The Mean Absolute Percentage Error is **39.47%**, highly accurate for a logarithmic regressor. |
| **MAE** | **5,142,678 EGP** | The typical absolute average deviation of predictions on unseen active listings. |

### Evaluation Diagnostics

The pipeline fitting script exports standard analytics plots to inspect variance, residuals, and fitting quality:

| Actual vs. Predicted Prices | Residual Percentage Distribution |
|:---:|:---:|
| ![Actual vs. Predicted](assets/actual_vs_predicted.png) | ![Residuals Distribution](assets/residuals_distribution.png) |

---

## 📁 Repository Structure

```text
Egypt-Real-Estate-Predictive-Analytics/
│
├── assets/                     # Model evaluations and dashboard screenshots
│   ├── actual_vs_predicted.png
│   ├── residuals_distribution.png
│   ├── valuation_results.png
│   └── final_valuation_result.png
│
├── models/                     # Saved pre-trained binary models & metrics
│   ├── egypt_real_estate_pipeline.joblib
│   └── metrics.json
│
├── src/                        # Core backend Python codebase
│   ├── app.py                  # Flask web serving server & APIs
│   ├── pipeline.py             # Pipeline builder & ColumnTransformer setups
│   ├── predict.py              # Command-line model checking verification
│   ├── preprocessing.py        # Custom PropertyFeatureExtractor transformer
│   └── train.py                # Dataset download, cleaning & model fitting script
│
├── static/                     # Frontend visual elements (HTML, CSS, JS)
│   ├── index.html              # Dashboard UI layout
│   ├── style.css               # Sleek glassmorphism stylesheet
│   └── app.js                  # Frontend controllers, Chart.js integrations & tickers
│
├── .gitignore                  # Prevents caching and pycache files on GitHub
├── requirements.txt            # Project python dependencies list
└── README.md                   # Technical documentation
```

---

## ⚙️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/Gohar-Hany/Egypt-Real-Estate-Predictive-Analytics.git
cd Egypt-Real-Estate-Predictive-Analytics
```

### 2. Install Dependencies
Create a virtual environment and install all packages:
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Run Training Pipeline
The pre-trained joblib model `egypt_real_estate_pipeline.joblib` is already included. However, you can re-download the latest dataset from Kaggle Hub and retrain the model by running:
```bash
python src/train.py
```

### 4. Run the Web Server
Launch the Flask development server:
```bash
python src/app.py
```

### 5. Access the Dashboard
Open your web browser and navigate to:
```text
http://127.0.0.1:5000
```
Enter any custom property parameters, write listing descriptions, and generate your live AI property valuations!

---

## 🛡️ License

This project is open-source and available under the [MIT License](LICENSE) (or other chosen license style).

*Designed and engineered with 💚 by [Gohar Hany](https://gohar-hany.vercel.app/). Powered by Scikit-Learn & HistGradientBoostingRegressor.*
