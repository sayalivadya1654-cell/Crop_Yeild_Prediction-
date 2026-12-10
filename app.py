# ============================================
# CROPYIELD AI - STREAMLIT FRONTEND
# ============================================

import streamlit as st
import pandas as pd
import requests


# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="CropYield AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================
# API CONFIGURATION
# ============================================

API_URL = "http://127.0.0.1:8000/predict"

# ============================================
# CUSTOM CSS - PROFESSIONAL LIGHT THEME
# ============================================

st.markdown(
    """
    <style>

    /* =========================================================
       GLOBAL APPLICATION
    ========================================================= */

    .stApp {
        background-color: #F7F9F7;
        color: #17211B;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* General text */
    p, li, span, div {
        color: #17211B;
    }

    /* =========================================================
       MAIN HEADER
    ========================================================= */

    .main-title {
        font-size: 44px;
        font-weight: 800;
        color: #173F35 !important;
        margin-bottom: 4px;
        letter-spacing: -1px;
    }

    .subtitle {
        font-size: 19px;
        font-weight: 500;
        color: #4B5A52 !important;
        margin-bottom: 25px;
    }

    /* =========================================================
       SECTION HEADINGS
    ========================================================= */

    .section-title {
        font-size: 25px;
        font-weight: 750;
        color: #246B57 !important;
        margin-top: 15px;
        margin-bottom: 16px;
        letter-spacing: -0.2px;
    }

    /* =========================================================
       INPUT SECTION
    ========================================================= */

    div[data-testid="stTextInput"],
    div[data-testid="stNumberInput"] {
        background-color: #EAF3EE;
        border-radius: 10px;
        padding: 7px 10px 5px 10px;
        margin-bottom: 8px;
        border: 1px solid #D2E3D9;
    }

    /* Input labels */
    label {
        color: #20352B !important;
        font-weight: 650 !important;
    }

    /* Input boxes */
    div[data-baseweb="input"] {
        background-color: #FFFFFF !important;
        border: 1px solid #C9D8CF !important;
        border-radius: 8px !important;
    }

    input {
        color: #17211B !important;
        background-color: #FFFFFF !important;
        font-weight: 500 !important;
    }

    input::placeholder {
        color: #7A8981 !important;
    }

    div[data-baseweb="input"]:focus-within {
        border: 1px solid #246B57 !important;
        box-shadow: 0 0 0 2px rgba(36, 107, 87, 0.12);
    }

    /* =========================================================
       PREDICTION BUTTON
    ========================================================= */

    div.stButton > button {
        background-color: #246B57 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 9px !important;
        min-height: 48px;
        font-size: 16px !important;
        font-weight: 700 !important;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover {
        background-color: #173F35 !important;
        color: #FFFFFF !important;
        box-shadow: 0 5px 15px rgba(23, 63, 53, 0.20);
    }

    /* =========================================================
       RESULT METRICS
    ========================================================= */

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #D7E0DA;
        border-radius: 13px;
        padding: 20px;
        box-shadow: 0 3px 10px rgba(23, 33, 27, 0.05);
    }

    div[data-testid="stMetricLabel"] {
        color: #52635A !important;
        font-weight: 650 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #173F35 !important;
        font-weight: 800 !important;
    }

    /* =========================================================
       PREDICTION SUMMARY - BLUE/GREEN
    ========================================================= */

    .info-box {
        padding: 20px 22px;
        border-radius: 12px;
        background-color: #EEF4FF;
        border: 1px solid #D7E3F7;
        border-left: 5px solid #3B6EA8;
        color: #26394D !important;
        margin-top: 16px;
        margin-bottom: 22px;
        line-height: 1.65;
    }

    .info-box strong {
        color: #244C78 !important;
    }

    /* =========================================================
       SHAP / MODEL EXPLANATION
    ========================================================= */

    /* Section heading will be purple */
    .section-title:nth-of-type(2) {
        color: #76539A !important;
    }

    div[data-testid="stDataFrame"] {
        background-color: #FFFFFF;
        border: 1px solid #DDD5E7;
        border-radius: 11px;
        overflow: hidden;
    }

    /* =========================================================
       AI AGRICULTURAL ASSESSMENT
    ========================================================= */

    div[data-testid="stAlert"] {
        border-radius: 10px !important;
    }

    /* AI recommendation area */
    .ai-box {
        background-color: #FFF5E6;
        border: 1px solid #F0DFC2;
        border-left: 5px solid #C47A27;
        border-radius: 12px;
        padding: 20px 22px;
        color: #3E3022 !important;
        line-height: 1.7;
        margin-top: 12px;
    }

    .ai-box strong {
        color: #8A541D !important;
    }

    /* =========================================================
       EXPANDER
    ========================================================= */

    div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #D7E0DA !important;
        border-radius: 10px !important;
    }

    div[data-testid="stExpander"] summary {
        color: #173F35 !important;
        font-weight: 700 !important;
    }

    /* =========================================================
       SIDEBAR
    ========================================================= */

    section[data-testid="stSidebar"] {
        background-color: #E8F0EB !important;
        border-right: 1px solid #CFDDD4;
    }

    section[data-testid="stSidebar"] h2 {
        color: #173F35 !important;
        font-weight: 800 !important;
    }

    section[data-testid="stSidebar"] h3 {
        color: #246B57 !important;
        font-weight: 750 !important;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #31443A !important;
    }

    /* =========================================================
       SIDEBAR PIPELINE
    ========================================================= */

    section[data-testid="stSidebar"] strong {
        color: #173F35 !important;
    }

    /* =========================================================
       SUCCESS MESSAGE
    ========================================================= */

    div[data-testid="stAlert"] p {
        color: #24352C !important;
    }

    /* =========================================================
       CAPTIONS
    ========================================================= */

    [data-testid="stCaptionContainer"] {
        color: #66756D !important;
    }

    /* =========================================================
       DIVIDERS
    ========================================================= */

    hr {
        border-color: #D9E2DC !important;
    }

    /* =========================================================
       FOOTER - DARK CONTRAST AREA
    ========================================================= */

    .footer {
        text-align: center;
        background-color: #173F35;
        color: #F4F8F5 !important;
        font-size: 14px;
        margin-top: 35px;
        padding: 20px;
        border-radius: 12px;
    }

    .footer strong {
        color: #FFFFFF !important;
    }

    /* =========================================================
       SCROLLBAR
    ========================================================= */

    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #F7F9F7;
    }

    ::-webkit-scrollbar-thumb {
        background: #B8C9BE;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================
# SIDEBAR
# ============================================

with st.sidebar:

    st.markdown("## 🌾 CropYield AI")

    st.markdown(
        """
        **Intelligent Crop Yield Prediction
        & Decision Support System**
        """
    )

    st.divider()

    st.markdown("### 🔎 System Pipeline")

    st.markdown(
        """
        **1. Input Data**

        ↓

        **2. Random Forest Prediction**

        ↓

        **3. SHAP Explanation**

        ↓

        **4. Yield Evaluation**

        ↓

        **5. LLM Recommendation**
        """
    )

    st.divider()

    st.caption(
        "Powered by Machine Learning, SHAP, "
        "LangGraph and Generative AI."
    )


# ============================================
# HEADER
# ============================================

st.markdown(
    '<div class="main-title">🌾 CropYield AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Crop Yield Prediction & Decision Support System'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    """
    Enter the agricultural conditions below to generate a crop-yield
    prediction, understand the major model factors, and receive
    general agricultural recommendations.
    """
)

st.divider()


# ============================================
# INPUT SECTION
# ============================================

st.markdown(
    '<div class="section-title">🌱 Enter Crop Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)


# ============================================
# CATEGORICAL INPUTS
# ============================================

with col1:

    crop = st.text_input(
        "🌾 Crop",
        placeholder="Example: Wheat"
    )

    season = st.text_input(
        "🌤️ Season",
        placeholder="Example: Kharif"
    )

    state = st.text_input(
        "📍 State",
        placeholder="Example: Maharashtra"
    )


# ============================================
# NUMERICAL INPUTS - COLUMN 2
# ============================================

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


# ============================================
# NUMERICAL INPUTS - COLUMN 3
# ============================================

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
    # VALIDATE INPUTS
    # ----------------------------------------

    if not crop.strip():

        st.warning("⚠️ Please enter the Crop name.")

    elif not season.strip():

        st.warning("⚠️ Please enter the Season.")

    elif not state.strip():

        st.warning("⚠️ Please enter the State.")

    else:

        # ------------------------------------
        # CREATE API INPUT
        # ------------------------------------

        input_data = {
            "Crop": crop.strip(),
            "Crop_Year": int(crop_year),
            "Season": season.strip(),
            "State": state.strip(),
            "Area": float(area),
            "Annual_Rainfall": float(annual_rainfall),
            "Fertilizer": float(fertilizer),
            "Pesticide": float(pesticide),
            "Avg_Temperature": float(avg_temperature),
            "Max_Temperature": float(max_temperature),
            "Min_Temperature": float(min_temperature)
        }

        # ------------------------------------
        # CALL FASTAPI
        # ------------------------------------

        try:

            with st.spinner(
                "🔄 Running ML prediction, SHAP analysis "
                "and AI recommendation..."
            ):

                response = requests.post(
                    API_URL,
                    json=input_data,
                    timeout=120
                )

            # --------------------------------
            # SUCCESS
            # --------------------------------

            if response.status_code == 200:

                result = response.json()

                predicted_yield = result["predicted_yield"]
                yield_category = result["yield_category"]
                shap_explanation = result["shap_explanation"]
                recommendation = result["recommendation"]


                # ====================================
                # SUCCESS MESSAGE
                # ====================================

                st.success(
                    "✅ Crop yield analysis completed successfully!"
                )


                # ====================================
                # RESULT HEADER
                # ====================================

                st.markdown(
                    '<div class="section-title">'
                    '📊 Prediction Results'
                    '</div>',
                    unsafe_allow_html=True
                )


                # ====================================
                # RESULT METRICS
                # ====================================

                result_col1, result_col2, result_col3 = st.columns(3)


                with result_col1:

                    st.metric(
                        label="🌾 Predicted Yield",
                        value=f"{predicted_yield:.2f}"
                    )

                    st.caption(
                        "Model-predicted production per unit "
                        "of cultivated area."
                    )


                with result_col2:

                    st.metric(
                        label="📈 Yield Category",
                        value=yield_category
                    )


                with result_col3:

                    st.metric(
                        label="🌱 Crop",
                        value=crop
                    )


                # ====================================
                # PREDICTION SUMMARY
                # ====================================

                st.markdown(
                    f"""
                    <div class="info-box">

                    <strong>Prediction Summary</strong><br><br>

                    The Random Forest model predicted a crop yield of
                    <strong>{predicted_yield:.2f}</strong> for
                    <strong>{crop}</strong> in
                    <strong>{state}</strong>.

                    The prediction has been classified as
                    <strong>{yield_category}</strong>.

                    </div>
                    """,
                    unsafe_allow_html=True
                )


                # ====================================
                # SHAP EXPLANATION
                # ====================================

                st.markdown(
                    '<div class="section-title">'
                    '🔍 Model Explanation'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.write(
                    """
                    SHAP shows how the most important input features
                    contributed to this individual prediction relative
                    to the model baseline.
                    """
                )


                if shap_explanation:

                    shap_df = pd.DataFrame(
                        shap_explanation
                    )

                    shap_df = shap_df[
                        [
                            "feature",
                            "value",
                            "shap_value",
                            "impact"
                        ]
                    ]

                    shap_df.columns = [
                        "Feature",
                        "Input Value",
                        "SHAP Contribution",
                        "Absolute Impact"
                    ]


                    st.dataframe(
                        shap_df,
                        use_container_width=True,
                        hide_index=True
                    )


                    st.caption(
                        "Positive SHAP values pushed the prediction "
                        "higher relative to the model baseline, while "
                        "negative values pushed it lower. SHAP values "
                        "do not imply causation."
                    )


                # ====================================
                # AI RECOMMENDATION
                # ====================================

                st.markdown(
                    '<div class="section-title">'
                    '🤖 AI Agricultural Assessment'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.info(
                    "The following assessment is generated by the "
                    "LLM using the model prediction, yield category "
                    "and SHAP explanation."
                )

                st.markdown(recommendation)


                # ====================================
                # INPUT SUMMARY
                # ====================================

                st.divider()

                with st.expander(
                    "📋 View Input Details"
                ):

                    input_df = pd.DataFrame(
                        [input_data]
                    )

                    st.dataframe(
                        input_df,
                        use_container_width=True,
                        hide_index=True
                    )


            # ----------------------------------------
            # API ERROR
            # ----------------------------------------

            else:

                st.error(
                    f"❌ FastAPI returned an error "
                    f"(Status code: {response.status_code})."
                )

                try:

                    error_detail = response.json()

                    st.json(error_detail)

                except Exception:

                    st.text(response.text)


        # ----------------------------------------
        # CONNECTION / OTHER ERROR
        # ----------------------------------------

        except requests.exceptions.ConnectionError:

            st.error(
                """
                ❌ Could not connect to the FastAPI server.

                Please make sure FastAPI is running:

                `uvicorn api.main:app`
                """
            )


        except requests.exceptions.Timeout:

            st.error(
                """
                ⏱️ The prediction request took too long.

                Please check whether the FastAPI server and
                Groq API are running correctly.
                """
            )


        except Exception as e:

            st.error(
                "❌ An unexpected error occurred."
            )

            st.exception(e)


# ============================================
# FOOTER
# ============================================

st.divider()

st.markdown(
    """
    <div class="footer">

    🌾 <strong>CropYield AI</strong><br>

    Machine Learning + SHAP + LangGraph + Generative AI

    </div>
    """,
    unsafe_allow_html=True
)