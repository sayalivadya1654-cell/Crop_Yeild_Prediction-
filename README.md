# 🌾 CropYield AI — Intelligent Crop Yield Prediction & Decision Support System

An end-to-end **Machine Learning + Generative AI application** that predicts crop yield, explains the model's prediction using **SHAP**, evaluates the predicted yield, and generates **AI-powered agricultural recommendations** using **LangChain and Groq LLM**.   

The project combines **Machine Learning, Explainable AI, Generative AI, LangGraph, FastAPI, Streamlit, and Docker** into a complete AI application.

---

## 🚀 Project Overview

Crop yield prediction can help farmers and agricultural stakeholders estimate expected crop yield using historical agricultural, crop, and environmental information.

**CropYield AI** goes beyond simple prediction.

The system:

1. Accepts crop and environmental information.
2. Uses a trained **Random Forest regression model** to predict crop yield.
3. Uses **SHAP** to explain which features contributed most to the prediction.
4. Categorizes the predicted yield as **Low, Medium, or High**.
5. Uses a **Groq-powered LLM through LangChain** to convert the ML results into a human-readable explanation and general agricultural recommendations.
6. Uses **LangGraph** to orchestrate the complete AI workflow.
7. Exposes the system through a **FastAPI REST API**.
8. Provides an interactive **Streamlit frontend**.
9. Supports containerized deployment using **Docker**.

---

# 🎯 Key Features

### Machine Learning

- Exploratory Data Analysis
- Data preprocessing
- Numerical feature scaling
- Categorical feature encoding
- Train-test split
- Multiple regression algorithms
- Model comparison
- MAE, RMSE and R² evaluation
- Model serialization using Joblib
- Production-ready Random Forest pipeline

### Explainable AI

- SHAP-based prediction explanation
- Feature-level contribution analysis
- Top contributing features
- Positive and negative SHAP contributions
- Aggregation of one-hot encoded categorical features

### Generative AI

- Groq LLM integration
- LangChain prompt pipeline
- ML prediction explanation
- SHAP-aware explanation
- General agricultural recommendations
- Controlled prompt to avoid unsupported numerical claims
- LLM used as an explanation and recommendation layer rather than the prediction model

### LangGraph

- Stateful workflow
- Modular nodes
- Prediction node
- SHAP explanation node
- Yield evaluation node
- LLM recommendation node
- Sequential workflow orchestration

### Backend

- FastAPI REST API
- Pydantic request validation
- `/predict` endpoint
- Swagger API documentation
- JSON-based input/output

### Frontend

- Streamlit interface
- Agricultural input form
- Prediction display
- Yield category
- SHAP explanation table
- AI-generated recommendations
- Input summary

### Deployment

- Dockerized FastAPI backend
- Python 3.10 Docker image
- Environment variable support
- Docker port mapping
- `.dockerignore`

---

# 🧠 System Architecture

```text
                    ┌─────────────────────┐
                    │   Streamlit UI      │
                    │   User Input        │
                    └──────────┬──────────┘
                               │
                               │ HTTP POST
                               ▼
                    ┌─────────────────────┐
                    │     FastAPI         │
                    │   /predict API      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     LangGraph       │
                    │    Orchestrator     │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
              ▼                ▼                ▼
       ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
       │ Random      │  │    SHAP     │  │    Yield    │
       │ Forest      │  │ Explanation │  │ Evaluation  │
       │ Prediction  │  │             │  │             │
       └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
              │                │                │
              └────────────────┼────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ LangChain + Groq    │
                    │ LLM Recommendation  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    JSON Response    │
                    │ Prediction          │
                    │ SHAP Explanation    │
                    │ Category            │
                    │ Recommendation      │
                    └─────────────────────┘
```

---

# 📊 Dataset

The project uses a crop-yield dataset containing agricultural, crop-related, and environmental information.

### Input Features

| Feature | Description |
|---|---|
| Crop | Crop type |
| Crop_Year | Year of cultivation |
| Season | Agricultural season |
| State | State/location |
| Area | Cultivated area |
| Annual_Rainfall | Annual rainfall value |
| Fertilizer | Fertilizer input |
| Pesticide | Pesticide input |
| Avg_Temperature | Average temperature |
| Max_Temperature | Maximum temperature |
| Min_Temperature | Minimum temperature |

### Target

**Yield**

The target variable represents the crop yield that the machine learning model predicts.

---

# 🔍 Exploratory Data Analysis

EDA was performed to understand the structure and characteristics of the dataset.

The analysis includes:

- Dataset shape
- Data types
- Summary statistics
- Missing-value analysis
- Duplicate analysis
- Feature distributions
- Categorical feature analysis
- Numerical feature analysis
- Correlation analysis
- Relationship between input features and yield
- Data visualization

The EDA notebook is available at:

```text
notebooks/01_EDA_Preprocessing.ipynb
```

---

# ⚙️ Data Preprocessing

The dataset contains both numerical and categorical features.

### Numerical Features

```text
Crop_Year
Area
Annual_Rainfall
Fertilizer
Pesticide
Avg_Temperature
Max_Temperature
Min_Temperature
```

Numerical features are transformed using:

```text
StandardScaler
```

### Categorical Features

```text
Crop
Season
State
```

Categorical features are transformed using:

```text
OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)
```

### Preprocessing Pipeline

Scikit-learn's `ColumnTransformer` is used to apply different preprocessing operations to numerical and categorical features.

The complete preprocessing and model pipeline is serialized using **Joblib**.

This ensures that the same preprocessing logic is used during prediction.

---

# 🤖 Machine Learning Models

Five regression algorithms were implemented and compared.

### 1. Linear Regression

A baseline regression model used to establish initial performance.

### 2. Ridge Regression

Linear regression with L2 regularization.

### 3. K-Nearest Neighbors Regression

Predicts the target based on neighboring training observations.

### 4. Random Forest Regression

An ensemble of decision trees that combines multiple trees to produce the final prediction.

### 5. XGBoost Regression

A gradient-boosting based regression model used for comparison.

---

# 📈 Model Evaluation

The models were evaluated using three metrics.

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Penalizes larger prediction errors more strongly |
| R² Score | Measures how much variation in the target is explained by the model |

The models were trained and evaluated on an 80/20 train-test split.

### Best Performing Model

The Random Forest model achieved the strongest overall performance among the tested models in the initial evaluation.

Example result:

```text
MAE  : 11.3601
RMSE : 165.5965
R²   : 0.9658
```

The final Random Forest preprocessing + model pipeline is saved as:

```text
Models/random_forest_pipeline.pkl
```

---

# 💾 Model Serialization

The project stores trained models using **Joblib**.

Saved models include:

```text
Models/
│
├── linear_regression.pkl
├── ridge_regression.pkl
├── knn_regression.pkl
├── random_forest.pkl
├── xgboost.pkl
└── random_forest_pipeline.pkl
```

The final pipeline contains both:

```text
Preprocessing
      +
Random Forest Model
```

This allows the application to directly pass raw user input to the trained pipeline.

---

# 🔮 Machine Learning Prediction

The prediction layer loads the trained pipeline and accepts user input as a Python dictionary.

Example:

```python
input_data = {
    "Crop": "Wheat",
    "Crop_Year": 2023,
    "Season": "Kharif",
    "State": "Maharashtra",
    "Area": 112,
    "Annual_Rainfall": 1020,
    "Fertilizer": 760,
    "Pesticide": 110,
    "Avg_Temperature": 25.1,
    "Max_Temperature": 42.63,
    "Min_Temperature": 30
}
```

The model returns the predicted yield.

Example:

```text
Predicted Yield:
1.61749
```

---

# 🔎 Explainable AI with SHAP

A prediction alone does not explain **why** the model produced that result.

Therefore, the project uses **SHAP — SHapley Additive exPlanations**.

SHAP identifies how individual features contributed to a particular model prediction relative to the model's baseline.

Example:

```text
Crop                 → SHAP: -53.03
Area                 → SHAP: -8.85
Avg_Temperature      → SHAP: -7.86
Min_Temperature      → SHAP: -5.57
State                → SHAP: -1.96
```

### How to interpret SHAP

A positive SHAP value means:

```text
The feature pushed this prediction higher
relative to the model baseline.
```

A negative SHAP value means:

```text
The feature pushed this prediction lower
relative to the model baseline.
```

### Important

SHAP values represent **model contributions, not causal relationships**.

For example:

```text
"Temperature had a negative contribution to this prediction."
```

is appropriate.

Avoid saying:

```text
"Temperature caused the yield to decrease."
```

because SHAP does not establish causality.

---

# 🏷️ Yield Evaluation

After prediction, the system categorizes the predicted yield.

Current logic:

```text
Yield < 1       → Low
1 ≤ Yield < 2   → Medium
Yield ≥ 2       → High
```

Example:

```text
Predicted Yield: 0.78

Yield Category: Low
```

This category is a project-defined classification layer based on the predicted value.

---

# 🧠 Generative AI Layer

The project uses **LangChain + Groq LLM** to transform the machine learning results into an understandable explanation.

The LLM receives:

```text
Predicted Yield
Yield Category
SHAP Explanation
```

It then generates:

```text
Yield Assessment
        +
Key Factors
        +
General Recommendations
```

The LLM does **not** perform the crop-yield prediction.

The prediction is performed by the trained Random Forest model.

The LLM acts as an:

```text
Explanation + Recommendation Layer
```

---

# 🔗 LangChain

LangChain is used to connect the structured ML output with the Groq LLM.

The basic pipeline is:

```text
Prompt
   ↓
Groq LLM
   ↓
Generated Recommendation
```

The project uses `ChatPromptTemplate` to create a structured prompt.

The prompt instructs the model to:

- Explain the predicted yield
- Explain important SHAP contributions
- Use actual input values
- Avoid causal interpretations
- Provide general agricultural recommendations
- Avoid inventing unsupported numerical information
- Avoid inventing measurement units

---

# 🧩 LangGraph Workflow

LangGraph is used to orchestrate the complete prediction and recommendation pipeline.

The workflow contains four nodes:

```text
START
  ↓
Prediction
  ↓
SHAP Explanation
  ↓
Yield Evaluation
  ↓
LLM Recommendation
  ↓
END
```

### Node 1 — Prediction

Runs the Random Forest model.

```text
Input
 ↓
Random Forest
 ↓
Predicted Yield
```

### Node 2 — Explanation

Runs SHAP.

```text
Input
 ↓
SHAP
 ↓
Top Feature Contributions
```

### Node 3 — Evaluation

Converts the prediction into:

```text
Low
Medium
High
```

### Node 4 — Recommendation

Passes the ML results to the Groq LLM.

```text
Prediction
+
Yield Category
+
SHAP Explanation
        ↓
      LLM
        ↓
Explanation + Recommendations
```

---

# 🔄 LangGraph State

The workflow state contains:

```python
class CropState(TypedDict, total=False):

    input_data: Dict
    predicted_yield: float
    shap_explanation: List[Dict]
    yield_category: str
    recommendation: str
```

This allows each LangGraph node to read information produced by previous nodes.

---

# 🌐 FastAPI Backend

FastAPI provides the REST API layer.

The backend is located at:

```text
api/main.py
```

### Start FastAPI locally

From the project root:

```powershell
cd E:\Crop-Yield-Prediction
```

Then:

```powershell
uvicorn api.main:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

---

# 📚 FastAPI Swagger Documentation

Once FastAPI is running, open:

```text
http://127.0.0.1:8000/docs
```

This provides an interactive Swagger UI where the `/predict` endpoint can be tested.

Alternative:

```text
http://127.0.0.1:8000/redoc
```

---

# 📡 API Endpoint

### `POST /predict`

This endpoint accepts crop information and returns:

```text
Predicted Yield
Yield Category
SHAP Explanation
LLM Recommendation
```

### Example JSON Request

```json
{
    "Crop": "Wheat",
    "Crop_Year": 2023,
    "Season": "Kharif",
    "State": "Maharashtra",
    "Area": 112,
    "Annual_Rainfall": 1020,
    "Fertilizer": 760,
    "Pesticide": 110,
    "Avg_Temperature": 25.1,
    "Max_Temperature": 42.63,
    "Min_Temperature": 30
}
```

### Example Response Structure

```json
{
    "predicted_yield": 1.61749,
    "yield_category": "Medium",
    "shap_explanation": [
        {
            "feature": "Crop",
            "value": "Wheat",
            "shap_value": -60.9775,
            "impact": 60.9775
        }
    ],
    "recommendation": "..."
}
```

The exact SHAP values and recommendation will vary depending on the input.

---

# 🖥️ Streamlit Frontend

The Streamlit application provides the user interface.

Start it using:

```powershell
streamlit run app.py
```

The application will open in the browser.

Typical URL:

```text
http://localhost:8501
```

---

# 🔄 Complete Application Flow

The complete system works as follows:

```text
User enters agricultural information
                ↓
          Streamlit UI
                ↓
        HTTP POST Request
                ↓
            FastAPI
                ↓
           LangGraph
                ↓
      ┌─────────┴─────────┐
      ↓                   ↓
Random Forest           SHAP
Prediction             Explanation
      ↓                   ↓
      └─────────┬─────────┘
                ↓
        Yield Evaluation
                ↓
        LangChain + Groq
                ↓
     AI Explanation +
     General Recommendations
                ↓
          JSON Response
                ↓
          Streamlit UI
```

---

# 🧪 Testing Individual Components

The project contains separate test files so that individual components can be tested independently.

---

## 1. Test Machine Learning

From the project root:

```powershell
python test_ml.py
```

This verifies:

- Model loading
- Prediction
- SHAP explanation

---

## 2. Test LLM

Run:

```powershell
python test_llm.py
```

This verifies:

- `.env` loading
- Groq API connection
- LLM response

---

## 3. Test LangGraph

Run:

```powershell
python test_graph.py
```

This verifies the complete LangGraph workflow:

```text
Prediction
     ↓
SHAP
     ↓
Evaluation
     ↓
LLM Recommendation
```

---

## 4. Display LangGraph Structure

Run:

```powershell
python show_graph.py
```

Expected workflow:

```text
START
  ↓
prediction
  ↓
explanation
  ↓
evaluation
  ↓
recommendation
  ↓
END
```

---

# 🔐 Environment Variables

The project uses a Groq API key.

Create a `.env` file in the project root:

```text
GROQ_API_KEY=your_groq_api_key
```

Example:

```text
E:\Crop-Yield-Prediction\.env
```

### Important

Never commit the `.env` file to GitHub.

The `.gitignore` should contain:

```text
.env
```

---

# 📦 Installation

## 1. Clone the repository

```powershell
git clone https://github.com/sayalivadya1654-cell/Crop_Yeild_Prediction-.git
```

Move into the project:

```powershell
cd Crop_Yeild_Prediction-
```

---

## 2. Create virtual environment

```powershell
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

You should see:

```text
(venv)
```

at the beginning of the terminal.

---

## 3. Install dependencies

```powershell
pip install -r requirements.txt
```

If dependencies are being installed for the first time, this may take some time because the project contains ML, SHAP, LangChain, FastAPI and Streamlit libraries.

---

# ▶️ Running the Project Locally

There are two main services:

```text
FastAPI Backend
+
Streamlit Frontend
```

## Terminal 1 — Start FastAPI

Open PowerShell:

```powershell
cd E:\Crop-Yield-Prediction
venv\Scripts\activate
```

Run:

```powershell
uvicorn api.main:app --reload
```

Keep this terminal running.

---

## Terminal 2 — Start Streamlit

Open another PowerShell:

```powershell
cd E:\Crop-Yield-Prediction
venv\Scripts\activate
```

Run:

```powershell
streamlit run app.py
```

The Streamlit frontend will communicate with FastAPI.

---

# 🐳 Docker Deployment

The FastAPI backend can also be containerized using Docker.

The project contains:

```text
Dockerfile
.dockerignore
```

---

## Dockerfile

The Dockerfile uses:

```text
Python 3.10 Slim
```

and installs the dependencies from:

```text
requirements.txt
```

The container starts FastAPI using Uvicorn.

---

# 🐳 Docker Commands

## 1. Verify Docker

Make sure Docker Desktop is running.

Check:

```powershell
docker info
```

You can also run:

```powershell
docker ps
```

---

## 2. Build Docker Image

From the project root:

```powershell
cd E:\Crop-Yield-Prediction
```

Build:

```powershell
docker build -t crop-yield-ai .
```

Verify:

```powershell
docker images
```

You should see:

```text
crop-yield-ai
```

---

## 3. Run Docker Container

Run:

```powershell
docker run --env-file .env -p 8000:8000 crop-yield-ai
```

The container runs FastAPI on:

```text
http://localhost:8000
```

Swagger:

```text
http://localhost:8000/docs
```

---

# 🐳 Docker Architecture

```text
Windows Host
│
├── Streamlit
│     ↓
│   localhost:8000
│
└── Docker Container
      │
      ├── FastAPI
      ├── LangGraph
      ├── Random Forest
      ├── SHAP
      └── LangChain + Groq
```

The Docker container contains the backend application.

The `.env` file is passed at runtime:

```powershell
docker run --env-file .env -p 8000:8000 crop-yield-ai
```

The API key is therefore not baked into the Docker image.

---

# 🛑 Stop Docker Container

If the container is running in the current terminal:

```text
CTRL + C
```

To see running containers:

```powershell
docker ps
```

To stop a running container:

```powershell
docker stop <container_id>
```

To see all containers:

```powershell
docker ps -a
```

---

# 🗑️ Remove Docker Container

```powershell
docker rm <container_id>
```

Remove the image:

```powershell
docker rmi crop-yield-ai
```

---

# 📁 Project Structure

```text
Crop-Yield-Prediction/
│
├── Data/
│   └── Crop Yeild Data.csv
│
├── Models/
│   ├── linear_regression.pkl
│   ├── ridge_regression.pkl
│   ├── knn_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── random_forest_pipeline.pkl
│
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb
│   └── 02_Model_Training.ipynb
│
├── src/
│   ├── ML/
│   │   ├── model_loader.py
│   │   ├── predictor.py
│   │   └── explainer.py
│   │
│   ├── LLM/
│   │   ├── llm.py
│   │   └── prompts.py
│   │
│   └── GRAPH/
│       ├── state.py
│       ├── nodes.py
│       └── workflow.py
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── app.py
│
├── test_ml.py
├── test_llm.py
├── test_graph.py
├── show_graph.py
│
├── Dockerfile
├── .dockerignore
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

# 🧩 Component Responsibilities

| Component | Responsibility |
|---|---|
| `app.py` | Streamlit frontend |
| `api/main.py` | FastAPI backend |
| `api/schemas.py` | Request/response validation |
| `model_loader.py` | Loads trained ML pipeline |
| `predictor.py` | Generates yield prediction |
| `explainer.py` | Generates SHAP explanations |
| `llm.py` | Initializes Groq LLM |
| `prompts.py` | Defines LLM prompt |
| `state.py` | Defines LangGraph state |
| `nodes.py` | Defines LangGraph processing nodes |
| `workflow.py` | Builds LangGraph workflow |
| `test_ml.py` | Tests ML layer |
| `test_llm.py` | Tests LLM |
| `test_graph.py` | Tests complete LangGraph workflow |
| `show_graph.py` | Displays LangGraph structure |
| `Dockerfile` | Defines backend container |
| `.dockerignore` | Excludes unnecessary Docker files |

---

# 🛠️ Technologies Used

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

### Explainable AI

- SHAP

### Generative AI

- LangChain
- LangGraph
- Groq
- `openai/gpt-oss-120b`

### Backend

- FastAPI
- Pydantic
- Uvicorn

### Frontend

- Streamlit

### Visualization

- Matplotlib
- Seaborn

### Deployment

- Docker

### Development

- Git
- GitHub
- Jupyter Notebook

---

# 📌 Complete Command Reference

## Environment Setup

```powershell
cd E:\Crop-Yield-Prediction
```

Create environment:

```powershell
python -m venv venv
```

Activate:

```powershell
venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

---

## Test ML

```powershell
python test_ml.py
```

---

## Test LLM

```powershell
python test_llm.py
```

---

## Test LangGraph

```powershell
python test_graph.py
```

---

## Show LangGraph

```powershell
python show_graph.py
```

---

## Run FastAPI

```powershell
uvicorn api.main:app --reload
```

API:

```text
http://127.0.0.1:8000
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

---

## Run Streamlit

```powershell
streamlit run app.py
```

Frontend:

```text
http://localhost:8501
```

---

## Docker

Check Docker:

```powershell
docker info
```

Build:

```powershell
docker build -t crop-yield-ai .
```

Run:

```powershell
docker run --env-file .env -p 8000:8000 crop-yield-ai
```

Check containers:

```powershell
docker ps
```

Stop:

```powershell
docker stop <container_id>
```

Remove:

```powershell
docker rm <container_id>
```

Remove image:

```powershell
docker rmi crop-yield-ai
```

---

# 🧪 Example End-to-End Input

```json
{
    "Crop": "Wheat",
    "Crop_Year": 2023,
    "Season": "Kharif",
    "State": "Maharashtra",
    "Area": 112,
    "Annual_Rainfall": 1020,
    "Fertilizer": 760,
    "Pesticide": 110,
    "Avg_Temperature": 25.1,
    "Max_Temperature": 42.63,
    "Min_Temperature": 30
}
```

The system processes the input through:

```text
Input
 ↓
Preprocessing
 ↓
Random Forest
 ↓
Predicted Yield
 ↓
SHAP
 ↓
Feature Contributions
 ↓
Yield Evaluation
 ↓
LangChain
 ↓
Groq LLM
 ↓
Agricultural Explanation
 ↓
Recommendations
```

---

# 🎯 Project Outcome

CropYield AI demonstrates a complete modern AI application pipeline:

```text
Data
 ↓
EDA
 ↓
Preprocessing
 ↓
Model Training
 ↓
Model Comparison
 ↓
Evaluation
 ↓
Model Serialization
 ↓
Prediction
 ↓
Explainable AI
 ↓
LangGraph
 ↓
LangChain + LLM
 ↓
FastAPI
 ↓
Streamlit
 ↓
Docker
```

The project demonstrates how a traditional machine learning prediction system can be extended with **Explainable AI and Generative AI** to make model outputs easier to understand and more useful to end users.

---

# 🚧 Future Improvements

Possible future versions can include:

- RAG-based agricultural knowledge retrieval
- Crop-specific knowledge base
- Weather API integration
- Soil information integration
- Location-aware recommendations
- Historical yield trend analysis
- More advanced model tuning
- Model monitoring
- Prediction confidence / uncertainty estimation
- Docker Compose for frontend + backend
- Cloud deployment
- Authentication and API security

---

# 🌐 Demo

**Live Streamlit Demo:**

https://sayalivadya1654-cell-crop-yeild-prediction--app-iavyzj.streamlit.app/

---

# 👩‍💻 Author

## Sayali Vaidya

**Data Science | Machine Learning | Generative AI**

GitHub:  
https://github.com/sayalivadya1654-cell

LinkedIn:  
https://www.linkedin.com/in/sayali-vaidya-369a6b279/

---

## ⭐ Project Summary

**CropYield AI is an end-to-end intelligent crop yield prediction and decision-support system that combines Random Forest regression, SHAP explainability, LangGraph workflow orchestration, LangChain, Groq LLMs, FastAPI, Streamlit, and Docker to transform agricultural input data into predictions, interpretable model insights, and AI-generated general recommendations.**
