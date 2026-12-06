# ============================================
# CROP YIELD PREDICTION - STREAMLIT APP
# ============================================

import streamlit as st
import pandas as pd
import joblib


# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="CropYield AI",
    page_icon="🌾",
    layout="wide"
)


# ============================================
# LOAD MODEL
# ============================================
from pathlib import Path
import joblib
import streamlit as st

# Get the folder where app.py is located
BASE_DIR = Path(__file__).resolve().parent

# Path to model inside the GitHub project
MODEL_PATH = BASE_DIR / "Models" / "random_forest_pipeline.pkl"

try:
    model = joblib.load(MODEL_PATH)

except Exception as e:
    st.error("❌ Model could not be loaded.")
    st.error(f"Error: {e}")
    st.stop()


# ============================================
# TITLE
# ============================================

st.title("🌾 CropYield AI")
st.subheader("Crop Yield Prediction System")

st.write(
    """
    Enter the agricultural information below to predict
    the expected crop yield.
    """
)

st.divider()


# ============================================
# INPUT SECTION
# ============================================

st.header("🌱 Enter Crop Information")


col1, col2, col3 = st.columns(3)


# --------------------------------------------
# CATEGORICAL INPUTS
# --------------------------------------------

with col1:

    crop = st.text_input(
        "🌾 Crop",
        placeholder="Example: Rice"
    )

    season = st.text_input(
        "🌤️ Season",
        placeholder="Example: Kharif"
    )

    state = st.text_input(
        "📍 State",
        placeholder="Example: Maharashtra"
    )


# --------------------------------------------
# NUMERICAL INPUTS
# --------------------------------------------

with col2:

    crop_year = st.number_input(
        "📅 Crop Year",
        min_value=1900,
        max_value=2100,
        value=2024,
        step=1
    )

    area = st.number_input(
        "🌱 Area",
        min_value=0.0,
        value=100.0,
        step=1.0
    )

    annual_rainfall = st.number_input(
        "🌧️ Annual Rainfall",
        min_value=0.0,
        value=1000.0,
        step=10.0
    )

    fertilizer = st.number_input(
        "🧪 Fertilizer",
        min_value=0.0,
        value=500.0,
        step=10.0
    )


with col3:

    pesticide = st.number_input(
        "🦠 Pesticide",
        min_value=0.0,
        value=100.0,
        step=10.0
    )

    avg_temperature = st.number_input(
        "🌡️ Average Temperature",
        min_value=-50.0,
        max_value=60.0,
        value=25.0,
        step=0.1
    )

    max_temperature = st.number_input(
        "🔥 Maximum Temperature",
        min_value=-50.0,
        max_value=70.0,
        value=35.0,
        step=0.1
    )

    min_temperature = st.number_input(
        "❄️ Minimum Temperature",
        min_value=-50.0,
        max_value=60.0,
        value=15.0,
        step=0.1
    )


st.divider()


# ============================================
# PREDICTION BUTTON
# ============================================

predict_button = st.button(
    "🌾 Predict Crop Yield",
    type="primary",
    use_container_width=True
)


# ============================================
# PREDICTION
# ============================================

if predict_button:

    # ----------------------------------------
    # VALIDATE CATEGORICAL INPUTS
    # ----------------------------------------

    if not crop.strip():
        st.warning("⚠️ Please enter the Crop name.")

    elif not season.strip():
        st.warning("⚠️ Please enter the Season.")

    elif not state.strip():
        st.warning("⚠️ Please enter the State.")

    else:

        # ------------------------------------
        # CREATE INPUT DATAFRAME
        # ------------------------------------

        input_data = pd.DataFrame({
            "Crop_Year": [crop_year],
            "Crop": [crop],
            "Season": [season],
            "State": [state],
            "Area": [area],
            "Annual_Rainfall": [annual_rainfall],
            "Fertilizer": [fertilizer],
            "Pesticide": [pesticide],
            "Avg_Temperature": [avg_temperature],
            "Max_Temperature": [max_temperature],
            "Min_Temperature": [min_temperature]
        })


        # ------------------------------------
        # MAKE PREDICTION
        # ------------------------------------

        try:

            prediction = model.predict(input_data)

            predicted_yield = prediction[0]


            # --------------------------------
            # DISPLAY RESULT
            # --------------------------------

            st.success("✅ Prediction completed successfully!")

            st.subheader("🌾 Predicted Crop Yield")

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:

                st.metric(
                    label="Predicted Yield",
                    value=f"{predicted_yield:.2f}"
                ) 
                st.caption(
                "Yield = production per unit of cultivated area."
                )

            with result_col2:

                st.metric(
                    label="Crop",
                    value=crop
                )

            with result_col3:

                st.metric(
                    label="State",
                    value=state
                )


            st.info(
                f"""
                Based on the information provided, the predicted
                crop yield is **{predicted_yield:.2f}**.
                """
                """ This represents the expected production per unit of
                cultivated area based on the input conditions.
                """
            )


            # --------------------------------
            # SHOW INPUT SUMMARY
            # --------------------------------

            with st.expander("📋 View Input Details"):

                st.dataframe(
                    input_data,
                    use_container_width=True
                )


        except Exception as e:

            st.error(
                "❌ An error occurred while making the prediction."
            )

            st.exception(e)


# ============================================
# FOOTER
# ============================================

st.divider()

st.caption(
    "🌾 CropYield AI | Machine Learning Regression "
    "using Random Forest"
)