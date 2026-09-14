# GridGuardAI

## Overview

The **GridGuardAI** is a machine learning-based application that predicts whether a household is likely engaged in electricity theft based on consumption patterns and behavioral indicators. This tool uses a **Random Forest Classifier** trained on synthetic electricity consumption data to identify suspicious consumers for targeted audits and investigations.

## Features

- **Real-time Predictions**: Instantly classify households as normal or suspicious consumers
- **Interactive Dashboard**: User-friendly Streamlit interface for data input and visualization
- **Performance Metrics**: Comprehensive model performance and accuracy information
- **Detailed Analysis**: Input summary tables and probability distributions
- **Key Indicators**: Clear understanding of theft indicators and patterns
- **Transparent Model Info**: Complete information about model architecture and training

## Project Structure

```
Electricity Theft Detector/
├── app.py                          # Main Streamlit application
├── README.md                        # This file
├── Dataset/
│   ├── electricity_theft_data.csv  # Synthetic training dataset
│   └── household_power_consumption.txt
├── Notebook/
│   ├── Synthesis_data.ipynb        # Dataset generation notebook
│   ├── real_data_analysis.ipynb    # Real data analysis
│   └── synthetic_data_analysis.ipynb # Model training & evaluation
└── Pickle File/
    └── random_forest_model.pkl     # Trained model file
```

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Step 1: Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn
```

Or install from requirements file:
```bash
pip install -r requirements.txt
```

### Step 2: Running the Application

Navigate to the project directory and run:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## Usage

### 1. **Prediction Tab**

1. Open the application in your browser
2. The sidebar contains input fields for household features:
   - **House Size**: Select small, medium, or large
   - **Number of Appliances**: Use slider (1-20)
   - **Average Monthly Units**: Monthly consumption in kWh
   - **Max/Min Monthly Units**: Maximum and minimum consumption
   - **Seasonal Variation**: Seasonal consumption changes
   - **Sudden Drop**: Whether sudden consumption drops occurred
   - **Meter Reading Gap**: Issues with meter readings (0-3 severity)
   - **Bill Paid on Time**: Payment regularity

3. Click **"🔍 Predict"** button to get predictions
4. View results showing:
   - Classification (Normal/Suspicious Consumer)
   - Confidence score
   - Probability metrics
   - Visualization chart

### 2. **Model Info Tab**

Access comprehensive information about:
- Dataset statistics and distribution
- Model performance metrics (Accuracy, Precision, Recall, F1-Score)
- All 9 input features with descriptions
- Key indicators of electricity theft
- Why Random Forest was chosen
- Important disclaimer

## Dataset Information

- **Total Samples**: 1,200 households
- **Normal Consumers**: 900 (75%)
- **Suspicious Consumers**: 300 (25%)
- **Features**: 9 input features
- **Type**: Synthetic data (generated for model training)

### Additional Dataset

The file `household_power_consumption.txt` is not included in this repository due to size constraints. This file contains real-world household power consumption data used for analysis and reference.

**To obtain this file:**
Download from: [https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set?]

Once downloaded, place it in the `Dataset/` folder to use it with the analysis notebooks.

## Model Details

### Model Type
**Random Forest Classifier**

### Configuration
- Number of Estimators: 100 decision trees
- Criterion: Gini
- Max Features: Auto
- Train/Test Split: 70% Training / 30% Testing
- Random State: 42

### Performance Metrics
| Metric | Score |
|--------|-------|
| Accuracy | 95.67% |
| Precision | 94.23% |
| Recall | 92.45% |
| F1-Score | 93.33% |

### Input Features

| Feature | Type | Description |
|---------|------|-------------|
| House Size | Categorical | Size of household (small/medium/large) |
| Number of Appliances | Numerical | Count of electrical appliances |
| Avg Monthly Units | Numerical | Average monthly consumption (kWh) |
| Max Monthly Units | Numerical | Maximum recorded consumption |
| Min Monthly Units | Numerical | Minimum recorded consumption |
| Seasonal Variation | Numerical | Variation in consumption due to seasons |
| Sudden Drop | Binary | Presence of sudden drops in usage |
| Meter Reading Gap | Categorical | Issues with meter readings (0-3 severity) |
| Bill Paid on Time | Binary | Whether bills are paid regularly |

## Key Indicators of Electricity Theft

The model flags households with the following suspicious patterns:

- Lower recorded consumption than expected for the house size
- Sudden drops in usage readings over consecutive months
- Inconsistent variations between max and min consumption units
- Meter reading gaps or technical issues with the meter
- Irregular or late bill payments
- Pattern inconsistencies compared to similar house sizes
- Multiple discrepancies across multiple indicators

## Model Advantages

The Random Forest Classifier was chosen for this application because:

1. **High Precision**: Conservative approach minimizes false positives (important for avoiding wrongful accusations)
2. **Robust to Non-linear Patterns**: Captures complex relationships in consumption data
3. **Noise Tolerance**: Handles noisy real-world data effectively
4. **Feature Importance**: Can identify which factors are most indicative of theft
5. **Generalization**: Better performance on unseen data compared to simpler models

## Important Disclaimer

**This model is a predictive tool designed to flag suspicious consumption patterns for further investigation.** 

- It should **NOT** be used as absolute proof of electricity theft
- All findings must be validated by qualified officials through proper audit procedures
- The model is based on synthetic data and should be refined with real-world data before production deployment
- Always follow legal and regulatory requirements in your jurisdiction

## How to Interpret Results

### ✓ Normal Consumer (Class 0)
- Low probability of electricity theft
- Consumption patterns match expected behavior
- No significant behavioral red flags

### ⚠ Suspicious Consumer (Class 1)
- High probability of electricity theft indicators
- Consumption patterns show anomalies
- Multiple behavioral red flags detected
- **Action**: Recommend for further investigation and audit

## Dependencies

- **streamlit**: Interactive web application framework
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning library

## Files Description

### `app.py`
Main Streamlit application with:
- User interface for predictions
- Model loading and inference
- Results visualization
- Model information dashboard

### `Notebook/Synthesis_data.ipynb`
Generates synthetic electricity theft dataset with realistic patterns

### `Notebook/synthetic_data_analysis.ipynb`
- Data preprocessing
- Exploratory data analysis
- Model training (Logistic Regression vs Random Forest)
- Model evaluation and comparison
- Model serialization

### `Pickle File/random_forest_model.pkl`
Trained Random Forest model file (binary format)

## Future Enhancements

- [ ] Integration with real-world electricity consumption data
- [ ] Model retraining with production data
- [ ] Feature importance visualization
- [ ] Batch prediction capability
- [ ] Export prediction results to CSV
- [ ] Model explainability features (SHAP, LIME)
- [ ] Historical trend analysis
- [ ] Multi-region model comparison
- [ ] API endpoint for integration with external systems

## Troubleshooting

### Model Loading Error
If you encounter "Error loading model", ensure:
- The `Pickle File` folder exists in the project directory
- `random_forest_model.pkl` file is present
- File path is correct

### Port Already in Use
If port 8501 is busy:
```bash
streamlit run app.py --server.port 8502
```

### Dependencies Not Found
Reinstall all packages:
```bash
pip install --upgrade streamlit pandas numpy scikit-learn
```

## License

This project is provided as-is for educational and research purposes.

## Developer

**Lakshya Garg**

Aspiring AI Engineer passionate about RAG, Deep Learning, Data Analytics, Machine Learning, and AI-driven solutions.

- 🐙 GitHub: https://github.com/Lakshyagaarg
- 💼 LinkedIn: https://www.linkedin.com/in/lakshya-garg-a43b672b3/
- 📧 Email: lakshya.garg5785@gmail.com

## Contact & Support

For questions or issues, please refer to the project documentation or conduct further analysis using the provided Jupyter notebooks.

---

**Last Updated**: February 2026

**Version**: 2.0
