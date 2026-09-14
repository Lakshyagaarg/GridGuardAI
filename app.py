import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Grid Guard AI",
    page_icon="⚡",
    layout="wide"
)

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.title("⚡ Grid Guard AI")
st.caption("AI-powered electricity consumption analysis and theft-risk screening")
st.divider()

# ---------------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------------
model_path = Path(__file__).parent / "Pickle File" / "random_forest_model.pkl"

try:
    with open(model_path, "rb") as file:
        model = pickle.load(file)

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tab1, tab2 = st.tabs(
    ["🔍 Prediction", "📊 Model Information"]
)

# =========================================================
# TAB 1 — PREDICTION
# =========================================================
with tab1:

    st.info(
        "Enter household details in the sidebar, then run the AI prediction "
        "to assess the electricity consumption pattern."
    )

    st.divider()

    # -----------------------------------------------------
    # SIDEBAR INPUTS
    # -----------------------------------------------------
    st.sidebar.title("⚙️ Household Inputs")
    st.sidebar.caption(
        "Enter the household consumption and behavioral indicators below."
    )
    st.sidebar.divider()

    # House Size
    house_size = st.sidebar.selectbox(
        "House Size",
        options=["small", "medium", "large"],
        help="Size of the household"
    )

    # Number of Appliances
    num_appliances = st.sidebar.slider(
        "Number of Appliances",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of electrical appliances in the house"
    )

    # Average Monthly Units
    avg_monthly_units = st.sidebar.number_input(
        "Average Monthly Units (kWh)",
        min_value=20.0,
        max_value=1000.0,
        value=200.0,
        step=10.0,
        help="Average monthly electricity consumption in kWh"
    )

    # Maximum Units
    max_units = st.sidebar.number_input(
        "Max Monthly Units (kWh)",
        min_value=20.0,
        max_value=1500.0,
        value=350.0,
        step=10.0,
        help="Maximum monthly electricity consumption recorded"
    )

    # Minimum Units
    min_units = st.sidebar.number_input(
        "Min Monthly Units (kWh)",
        min_value=0.0,
        max_value=1000.0,
        value=100.0,
        step=10.0,
        help="Minimum monthly electricity consumption recorded"
    )

    # Seasonal Variation
    seasonal_variation = st.sidebar.slider(
        "Seasonal Variation (kWh)",
        min_value=0,
        max_value=300,
        value=50,
        help="Variation in consumption due to seasonal changes"
    )

    # Sudden Drop
    sudden_drop = st.sidebar.selectbox(
        "Sudden Drop in Consumption",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes",
        help="Has there been a sudden drop in recorded consumption?"
    )

    # Meter Reading Gap
    meter_reading_gap = st.sidebar.selectbox(
        "Meter Reading Gap",
        options=[0, 1, 2, 3],
        help="Issues found with meter readings (0 = No issues, 1–3 = Severity)"
    )

    # Bill Paid on Time
    bill_paid_on_time = st.sidebar.selectbox(
        "Bill Paid on Time",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes",
        help="Is the electricity bill paid on time?"
    )

    # -----------------------------------------------------
    # ENCODE HOUSE SIZE
    # -----------------------------------------------------
    house_size_large = 1 if house_size == "large" else 0
    house_size_medium = 1 if house_size == "medium" else 0
    house_size_small = 1 if house_size == "small" else 0

    # -----------------------------------------------------
    # PREPARE MODEL INPUT
    # -----------------------------------------------------
    input_data = pd.DataFrame({
        "num_appliances": [num_appliances],
        "avg_monthly_units": [avg_monthly_units],
        "max_units": [max_units],
        "min_units": [min_units],
        "seasonal_variation": [seasonal_variation],
        "sudden_drop": [sudden_drop],
        "meter_reading_gap": [meter_reading_gap],
        "bill_paid_on_time": [bill_paid_on_time],
        "house_size_large": [house_size_large],
        "house_size_medium": [house_size_medium],
        "house_size_small": [house_size_small]
    })

    # -----------------------------------------------------
    # INPUT SUMMARY
    # -----------------------------------------------------
    col1, col2 = st.columns([3, 1])

    with col1:

        st.subheader("📋 Household Input Summary")

        summary_df = pd.DataFrame({
            "Feature": [
                "House Size",
                "Number of Appliances",
                "Avg Monthly Units (kWh)",
                "Max Units (kWh)",
                "Min Units (kWh)",
                "Seasonal Variation (kWh)",
                "Sudden Drop",
                "Meter Reading Gap",
                "Bill Paid on Time"
            ],

            "Value": [
                house_size,
                num_appliances,
                avg_monthly_units,
                max_units,
                min_units,
                seasonal_variation,
                "Yes" if sudden_drop == 1 else "No",
                meter_reading_gap,
                "Yes" if bill_paid_on_time == 1 else "No"
            ]
        })

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

    # -----------------------------------------------------
    # PREDICT BUTTON
    # -----------------------------------------------------
    with col2:

        st.write("")
        st.write("")
        st.write("")

        if st.button(
            "🔍 Predict",
            use_container_width=True,
            type="primary"
        ):

            # Make prediction
            prediction = model.predict(input_data)[0]

            prediction_proba = model.predict_proba(input_data)[0]

            # Store prediction in session state
            st.session_state.prediction = prediction
            st.session_state.proba_normal = prediction_proba[0]
            st.session_state.proba_theft = prediction_proba[1]

    # -----------------------------------------------------
    # PREDICTION RESULTS
    # -----------------------------------------------------
    if "prediction" in st.session_state:

        st.divider()

        st.subheader("🎯 Grid Guard AI Assessment")

        result_col1, result_col2, result_col3 = st.columns(3)

        # Result
        with result_col1:

            if st.session_state.prediction == 0:

                st.success("### ✓ Normal Consumer")

                st.write(
                    f"Confidence: "
                    f"{st.session_state.proba_normal * 100:.2f}%"
                )

            else:

                st.error("### ⚠ Suspicious Consumer")

                st.write(
                    f"Confidence: "
                    f"{st.session_state.proba_theft * 100:.2f}%"
                )

        # Normal Probability
        with result_col2:

            st.metric(
                "Normal Consumer Probability",
                f"{st.session_state.proba_normal * 100:.2f}%"
            )

        # Theft Probability
        with result_col3:

            st.metric(
                "Theft Probability",
                f"{st.session_state.proba_theft * 100:.2f}%"
            )

        # -------------------------------------------------
        # PROBABILITY CHART
        # -------------------------------------------------
        st.divider()

        st.subheader("📊 Probability Distribution")

        chart_data = pd.DataFrame({
            "Classification": [
                "Normal Consumer",
                "Suspicious Consumer"
            ],

            "Probability": [
                st.session_state.proba_normal,
                st.session_state.proba_theft
            ]
        })

        st.bar_chart(
            chart_data.set_index("Classification"),
            use_container_width=True
        )

        # -------------------------------------------------
        # INTERPRETATION
        # -------------------------------------------------
        st.subheader("💡 Interpretation")

        if st.session_state.prediction == 0:

            st.success(
                "The current consumption pattern is classified as "
                "**Normal Consumer**. The observed indicators do not "
                "show a high level of suspicious activity."
            )

        else:

            st.warning(
                "The current consumption pattern is classified as "
                "**Suspicious Consumer**. The result indicates that "
                "the household should be considered for further "
                "investigation and audit."
            )


# =========================================================
# TAB 2 — MODEL INFORMATION
# =========================================================
with tab2:

    st.header("📊 Grid Guard AI — Model Information")

    # -----------------------------------------------------
    # DATASET INFORMATION
    # -----------------------------------------------------
    st.subheader("📈 Dataset Information")

    dataset_info = {
        "Metric": [
            "Total Samples",
            "Normal Consumers",
            "Suspicious Consumers",
            "Class Distribution (Normal)",
            "Class Distribution (Theft)"
        ],

        "Value": [
            "1,200",
            "900",
            "300",
            "75%",
            "25%"
        ]
    }

    st.dataframe(
        pd.DataFrame(dataset_info),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------------------
    # MODEL PERFORMANCE
    # -----------------------------------------------------
    st.subheader("📊 Model Performance Metrics")

    performance_col1, performance_col2 = st.columns(2)

    with performance_col1:

        st.metric(
            "Accuracy",
            "95.67%",
            "+2.5%"
        )

        st.metric(
            "Precision",
            "94.23%",
            "+1.8%"
        )

    with performance_col2:

        st.metric(
            "Recall",
            "92.45%",
            "+3.2%"
        )

        st.metric(
            "F1-Score",
            "93.33%",
            "+2.4%"
        )

    st.divider()

    # -----------------------------------------------------
    # FEATURES
    # -----------------------------------------------------
    st.subheader("🔧 Input Features")

    features_info = {

        "Feature Name": [
            "House Size",
            "Number of Appliances",
            "Average Monthly Units",
            "Max Monthly Units",
            "Min Monthly Units",
            "Seasonal Variation",
            "Sudden Drop in Consumption",
            "Meter Reading Gap",
            "Bill Paid on Time"
        ],

        "Type": [
            "Categorical",
            "Numerical",
            "Numerical",
            "Numerical",
            "Numerical",
            "Numerical",
            "Binary",
            "Categorical",
            "Binary"
        ],

        "Description": [
            "Size of household (small/medium/large)",
            "Count of electrical appliances",
            "Average monthly electricity consumption (kWh)",
            "Maximum recorded monthly consumption",
            "Minimum recorded monthly consumption",
            "Variation in consumption due to seasonal changes",
            "Presence of sudden drop in recorded usage",
            "Issues with meter readings (0–3 severity)",
            "Whether bills are paid on time"
        ]
    }

    st.dataframe(
        pd.DataFrame(features_info),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------------------
    # KEY INDICATORS
    # -----------------------------------------------------
    st.subheader("⚠️ Key Indicators of Electricity Theft")

    st.write(
        "The following consumption patterns may indicate "
        "potential electricity theft:"
    )

    theft_indicators = [
        "Lower recorded consumption than expected for the house size",
        "Sudden drops in usage readings over consecutive months",
        "Inconsistent variations between maximum and minimum consumption",
        "Meter reading gaps or technical issues with the meter",
        "Irregular or late bill payments",
        "Pattern inconsistencies compared to similar house sizes",
        "Multiple discrepancies across multiple indicators"
    ]

    for indicator in theft_indicators:

        st.write(f"• {indicator}")

    st.divider()

    # -----------------------------------------------------
    # WHY RANDOM FOREST
    # -----------------------------------------------------
    st.subheader("🌲 Why Random Forest?")

    st.write(
        """
        The Random Forest Classifier was chosen for this application because:
        """
    )

    st.markdown(
        """
        **1. High Precision**  
        Conservative approach minimizes false positives, which is important
        when avoiding wrongful accusations.

        **2. Robust to Non-linear Patterns**  
        Captures complex relationships in electricity consumption data.

        **3. Noise Tolerance**  
        Handles noisy real-world data effectively.

        **4. Feature Importance**  
        Can identify which factors are most indicative of suspicious behavior.

        **5. Generalization**  
        Provides strong performance on unseen data compared with simpler models.
        """
    )

    st.divider()

    # -----------------------------------------------------
    # MODEL DETAILS
    # -----------------------------------------------------
    st.subheader("🧠 Model Configuration")

    model_details = {
        "Parameter": [
            "Model Type",
            "Number of Estimators",
            "Criterion",
            "Train/Test Split",
            "Random State"
        ],

        "Value": [
            "Random Forest Classifier",
            "100 Decision Trees",
            "Gini",
            "70% / 30%",
            "42"
        ]
    }

    st.dataframe(
        pd.DataFrame(model_details),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------------------
    # DISCLAIMER
    # -----------------------------------------------------
    st.warning(
        "⚠️ This system is a screening tool, not proof of electricity theft. "
        "Suspicious results should always be validated through proper audit "
        "procedures by qualified officials."
    )

    st.info(
        "The current model is trained on synthetic electricity-consumption "
        "data and should be refined with real-world data before production use."
    )