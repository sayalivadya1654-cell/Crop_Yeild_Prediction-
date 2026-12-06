# 🌾 Crop Yield Prediction

An end-to-end **Machine Learning regression project** that predicts crop yield based on agricultural, environmental, and crop-related features.

The project covers **EDA, data preprocessing, multiple regression models, model evaluation, model comparison, and Streamlit deployment**.

## 🚀 Project Overview

Crop yield prediction can help farmers and agricultural stakeholders estimate expected crop production using historical and environmental data.

This project builds a regression-based prediction system that takes crop and agricultural information as input and predicts the expected **crop yield**.

### Key Highlights

- Exploratory Data Analysis (EDA)
- Data preprocessing and feature transformation
- Categorical feature encoding using One-Hot Encoding
- Numerical feature scaling using StandardScaler
- Train-Test Split
- Multiple regression model comparison
- Evaluation using MAE, RMSE, and R²
- Model and preprocessor serialization using Joblib
- Interactive Streamlit web application

## 📊 Dataset

The dataset contains agricultural and environmental features such as:

- Crop
- Crop Year
- Season
- State
- Area
- Annual Rainfall
- Fertilizer
- Pesticide
- Average Temperature
- Maximum Temperature
- Minimum Temperature

### Target

**Yield**

The target variable represents the crop yield to be predicted.

## 🔍 Exploratory Data Analysis

EDA was performed to understand the dataset and identify patterns and relationships between agricultural features and crop yield.

The analysis includes:

- Dataset structure and summary statistics
- Missing-value analysis
- Feature distributions
- Categorical feature analysis
- Correlation analysis
- Relationship between input features and yield
- Data visualization

## ⚙️ Data Preprocessing

The following preprocessing techniques were applied:

- **Numerical Features:** StandardScaler
- **Categorical Features:** OneHotEncoder
- **Unknown Categories:** Handled using `handle_unknown="ignore"`
- **Train-Test Split:** 80% training and 20% testing
- **Preprocessing:** Implemented using Scikit-learn `ColumnTransformer`

The preprocessing object was saved using **Joblib** so that the same transformations can be applied during prediction.

## 🤖 Machine Learning Models

Five regression algorithms were implemented and compared:

1. **Linear Regression**
2. **Ridge Regression**
3. **K-Nearest Neighbors (KNN) Regression**
4. **Random Forest Regression**
5. **XGBoost Regression**

Each model was trained on the processed training data and evaluated on unseen test data.

## 📈 Model Evaluation

The models were evaluated using:

| Metric | Purpose |
|---|---|
| **MAE** | Measures average absolute prediction error |
| **RMSE** | Measures the square root of average squared error |
| **R² Score** | Measures how well the model explains variation in the target |

The models were compared based on their performance, and the model with the best overall performance was identified.

## 💾 Model Saving

The trained models and preprocessing pipeline were saved using **Joblib**.

Saved components include:

- Preprocessor
- Linear Regression model
- Ridge Regression model
- KNN Regression model
- Random Forest model
- XGBoost model

This allows the trained models to be reused without retraining them.

## 🖥️ Streamlit Application

A **Streamlit-based interactive UI** was developed for the prediction system.

Users can provide agricultural and environmental inputs through the interface and obtain a predicted crop yield.

### Application Flow

```text
User Input
    ↓
Data Preprocessing
    ↓
Trained Regression Model
    ↓
Predicted Crop Yield
    ↓
Streamlit UI
```

The Streamlit application provides a simple interface for interacting with the trained ML model without requiring users to run Python code manually.

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **XGBoost**
- **Joblib**
- **Streamlit**

## 🎯 Project Outcome

The project demonstrates a complete machine learning workflow:

**Data → EDA → Preprocessing → Model Training → Model Comparison → Evaluation → Model Saving → Streamlit Deployment**

This project provides a foundation for the next stage of the system, where **Generative AI and RAG-based agricultural assistance** can be integrated to provide knowledge-grounded recommendations along with crop yield predictions.

### 🔗 Demo

**[Live Streamlit Demo](https://sayalivadya1654-cell-crop-yeild-prediction--app-iavyzj.streamlit.app/)**

## 👩‍💻 Author

**Sayali Vaidya**

| Data Science | Machine Learning | Generative AI

**GitHub:** [Sayali Vaidya](https://github.com/sayalivadya1654-cell)

**LinkedIn:** [Sayali Vaidya](https://www.linkedin.com/in/sayali-vaidya-369a6b279)
