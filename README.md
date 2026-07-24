<div align="center">

# 🛒 Online Shoppers Purchase Prediction

### End-to-End MLOps Pipeline using FastAPI • Docker • MLflow • XGBoost • GitHub Actions • Render

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker)
![Render](https://img.shields.io/badge/Render-Live-success)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blueviolet)


</p>

---

### 🚀 Predict whether an online shopper will complete a purchase using Machine Learning and an end-to-end production-ready MLOps pipeline.

</div>

---

# 🌐 Live Demo

### 🔗 Application

https://shoppers-intent-mlops-1.onrender.com

---

### 🐳 Docker Hub

https://hub.docker.com/r/prasanna99rgb/shoppers-intent-mlops

---

### 💻 GitHub Repository

https://github.com/Prasanna99-rgb/shoppers-intent-mlops

---

# 📌 Project Overview

Understanding customer purchase intent is one of the most important business problems in e-commerce.

This project predicts whether a visitor is likely to complete a purchase based on browsing behaviour such as:

- Administrative Pages
- Informational Pages
- Product Related Pages
- Session Duration
- Bounce Rate
- Exit Rate
- Visitor Type
- Month
- Weekend
- Operating System
- Browser
- Region
- Traffic Type
- Page Value

The project follows a complete **production-ready MLOps workflow**, covering every stage from data extraction to cloud deployment.

---

# 🎯 Objectives

- Build an end-to-end Machine Learning pipeline
- Automate ETL
- Perform Feature Engineering
- Train multiple ML models
- Compare model performance
- Hyperparameter tuning
- Track experiments using MLflow
- Deploy using FastAPI
- Containerize using Docker
- Deploy on Render
- Enable future CI/CD automation

---

# 🏗️ High-Level Architecture

```text
                Dataset
                   │
                   ▼
             ETL Pipeline
                   │
                   ▼
         Data Preprocessing
                   │
                   ▼
        Feature Engineering
                   │
                   ▼
        Model Training
                   │
                   ▼
      Hyperparameter Tuning
                   │
                   ▼
       Model Evaluation
                   │
                   ▼
      MLflow Experiment Tracking
                   │
                   ▼
        Final Trained Model
                   │
                   ▼
             FastAPI Backend
                   │
                   ▼
      HTML + CSS + JavaScript
                   │
                   ▼
              Docker Image
                   │
                   ▼
             Docker Hub
                   │
                   ▼
              Render Cloud
                   │
                   ▼
         Live Prediction System
```

---

# ⭐ Key Features

✅ End-to-End MLOps Pipeline

✅ Feature Engineering

✅ Automated Prediction API

✅ MLflow Experiment Tracking

✅ Hyperparameter Tuning

✅ Dockerized Application

✅ Responsive Web Interface

✅ FastAPI REST API

✅ Cloud Deployment on Render

✅ Health Check Endpoint

✅ Production Ready Project Structure

---

# 📊 Machine Learning Workflow

```
Raw Data

↓

Extract

↓

Transform

↓

Load

↓

Feature Engineering

↓

Train-Test Split

↓

Model Training

↓

Hyperparameter Tuning

↓

Evaluation

↓

Best Model Selection

↓

Model Serialization (.pkl)

↓

FastAPI

↓

Prediction API

↓

Docker

↓

Render Deployment
```

---

# 🛠️ Technology Stack

## Programming Language

- Python 3.11

---

## Backend

- FastAPI
- Uvicorn

---

## Machine Learning

- Scikit-Learn
- XGBoost
- LightGBM
- Pandas
- NumPy
- Joblib

---

## Experiment Tracking

- MLflow

---

## Databases

- MySQL
- PostgreSQL

> Used during ETL and data engineering workflow.

---

## Frontend

- HTML5
- CSS3
- JavaScript

---

## Deployment

- Docker
- Docker Hub
- Render

---

## Version Control

- Git
- GitHub

---

## Testing

- Pytest

---

# 📂 Project Structure

```text
shoppers-intent-mlops/
│
├── api/
│   ├── main.py
│   ├── static/
│   └── templates/
│
├── artifacts/
│
├── data/
│
├── etl/
│   ├── extract.py
│   ├── transform.py
│   └── load.py
│
├── logs/
│
├── ml/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── mlflow_tracker.py
│
├── mlruns/
│
├── models/
│   ├── final_tuned_model.pkl
│   ├── final_model_metadata.json
│   ├── feature_columns.pkl
│   └── ...
│
├── monitoring/
│
├── notebook/
│
├── scheduler/
│
├── tests/
│
├── utils/
│
├── Dockerfile
├── docker-compose.yml (Optional)
├── requirements.txt
├── render.yaml
├── README.md
└── .github/
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/Prasanna99-rgb/shoppers-intent-mlops.git

cd shoppers-intent-mlops
```

---

## Create Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

---

# ▶️ Run Application

```bash
uvicorn api.main:app --reload
```

Open

```
http://localhost:8000
```

---

# 🐳 Docker Deployment

## Build Docker Image

```bash
docker build -t shoppers-intent-mlops .
```

---

## Run Docker Container

```bash
docker run -p 8000:8000 shoppers-intent-mlops
```

---

## Docker Hub

Pull Image

```bash
docker pull prasanna99rgb/shoppers-intent-mlops:latest
```

Run

```bash
docker run -p 8000:8000 prasanna99rgb/shoppers-intent-mlops:latest
```

---

# ☁️ Render Deployment

The application is deployed on **Render** using Docker.

Deployment includes:

- Docker Build
- Automatic Container Deployment
- Health Check Endpoint
- HTTPS Enabled
- Public URL

Live Application

```
https://shoppers-intent-mlops-1.onrender.com
```

---

# 📦 Requirements

Major Python packages used in this project:

- FastAPI
- Uvicorn
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- LightGBM
- MLflow
- Joblib
- SQLAlchemy
- PyMySQL
- psycopg2
- Jinja2
- Pytest

Install using

```bash
pip install -r requirements.txt
```

---

# 🔐 Environment Variables

Example

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_DATABASE=shoppers_db
MYSQL_USER=root
MYSQL_PASSWORD=your_password

POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DATABASE=shoppers_warehouse
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_password

MLFLOW_TRACKING_URI=./mlruns
```

> Keep your actual `.env` file private. Commit only `.env.example` to GitHub.

---

# ❤️ Health Check

```http
GET /health
```

Example Response

```json
{
    "status": "healthy",
    "model": "loaded"
}
```

This endpoint is used by Render to verify that the service is running correctly.

---

# 🤖 Machine Learning Pipeline

The project follows a complete end-to-end Machine Learning workflow, beginning with raw customer browsing data and ending with a production-ready prediction API.

---

## Pipeline Overview

```text
Raw Dataset
      │
      ▼
Extract
      │
      ▼
Transform
      │
      ▼
Load
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Train-Test Split
      │
      ▼
Model Training
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Model Evaluation
      │
      ▼
Best Model Selection
      │
      ▼
MLflow Tracking
      │
      ▼
Model Serialization
      │
      ▼
FastAPI Prediction API
      │
      ▼
Docker Deployment
      │
      ▼
Render Cloud
```

---

# 📊 Feature Engineering

To improve predictive performance, several domain-specific features were engineered.

| Feature | Description |
|---------|-------------|
| Admin_Duration_Per_Page | Administrative Duration ÷ Administrative Pages |
| Info_Duration_Per_Page | Informational Duration ÷ Informational Pages |
| ProductRelated_Duration_Per_Page | Product Duration ÷ Product Pages |
| Total_Pages_Visited | Total pages visited in the session |
| Total_Duration | Combined browsing duration |
| ProductRelated_Page_Share | Product page ratio |
| Visited_Administrative | Whether administrative pages were visited |
| Visited_Informational | Whether informational pages were visited |
| Has_PageValue | Indicates whether PageValue > 0 |
| Engagement_Score | Custom engagement metric derived from browsing behaviour |

These engineered features significantly improved model performance.

---

# 🧠 Models Evaluated

The following algorithms were trained and evaluated.

| Model | Status |
|---------|--------|
| Logistic Regression | Evaluated |
| Decision Tree | Evaluated |
| Random Forest | Evaluated |
| XGBoost | Evaluated |
| LightGBM | Evaluated |

Hyperparameter tuning was performed on the top-performing models before selecting the final production model.

---

# 🏆 Final Production Model

The deployed application uses the best-performing tuned model.

Model artifacts include:

```
models/
├── final_tuned_model.pkl
├── final_model_metadata.json
├── feature_columns.pkl
```

The model metadata stores:

- Feature column order
- Decision threshold
- Model name
- Additional metadata required during inference

---

# 📈 Prediction Workflow

```text
User Input
      │
      ▼
Input Validation
      │
      ▼
Feature Engineering
      │
      ▼
One-Hot Encoding
      │
      ▼
Column Alignment
      │
      ▼
Load Trained Model
      │
      ▼
Predict Probability
      │
      ▼
Apply Decision Threshold
      │
      ▼
Prediction Response
```

---

# 🔄 MLflow Experiment Tracking

The project integrates **MLflow** for experiment management.

Tracked information includes:

- Model Parameters
- Training Metrics
- Evaluation Metrics
- Hyperparameters
- Model Artifacts
- Feature Importance
- Evaluation Plots
- Serialized Model

This enables reproducibility and comparison across multiple experiments.

---

# 📊 Prediction Output

The prediction API returns:

- Purchase Probability
- Decision Threshold
- Prediction Label
- Human-readable Message

Example:

```json
{
    "purchase_probability": 0.6711,
    "threshold": 0.39,
    "prediction": 1,
    "message": "Customer WILL Purchase"
}
```

---

# 🌐 API Documentation

## Home

```http
GET /
```

Returns the web interface.

---

## Prediction

```http
POST /predict
```

Accepts customer browsing behaviour and returns purchase prediction.

Example Response

```json
{
    "purchase_probability": 0.6711,
    "threshold": 0.39,
    "prediction": 1,
    "message": "Customer WILL Purchase"
}
```

---

## Health Check

```http
GET /health
```

Response

```json
{
    "status": "healthy",
    "model": "loaded"
}
```

---

# 📷 Application Screenshots

Add screenshots here after uploading them to GitHub.

Example:

```
docs/images/

home.png

prediction.png

docker.png

mlflow.png

render.png
```

Example Markdown:

```markdown
## Home Page

![Home](docs/images/home.png)

## Prediction Result

![Prediction](docs/images/prediction.png)

## MLflow Dashboard

![MLflow](docs/images/mlflow.png)

## Docker Deployment

![Docker](docs/images/docker.png)
```

---

# 🚀 Performance Highlights

✔ End-to-End MLOps Pipeline

✔ Automated Feature Engineering

✔ Production-ready FastAPI API

✔ MLflow Experiment Tracking

✔ Docker Containerization

✔ Cloud Deployment on Render

✔ Interactive Web Interface

✔ Real-Time Prediction

✔ Modular Project Structure

✔ Scalable Deployment Architecture

---

# ⭐ Why This Project?

This project demonstrates the complete lifecycle of a production-ready Machine Learning application rather than just model training.

It showcases practical skills across:

- Data Engineering
- Machine Learning
- Feature Engineering
- Model Evaluation
- Experiment Tracking
- Backend Development
- REST API Development
- Docker Containerization
- Cloud Deployment
- MLOps Best Practices

Unlike notebook-only projects, this solution is deployed as a real web application and can be accessed through a public URL.

---

# 🏆 Project Highlights

✔ End-to-End Machine Learning Pipeline

✔ Production-ready FastAPI Backend

✔ Interactive Frontend using HTML, CSS & JavaScript

✔ MLflow Experiment Tracking

✔ Feature Engineering Pipeline

✔ Hyperparameter Tuning

✔ Dockerized Deployment

✔ Docker Hub Integration

✔ Cloud Deployment on Render

✔ Health Monitoring Endpoint

✔ Modular Code Architecture

✔ Recruiter-Friendly Project Structure

---

# 📈 Future Improvements

The following enhancements are planned:

- [ ] GitHub Actions CI/CD Pipeline
- [ ] Automated Docker Image Build & Push
- [ ] Automatic Render Deployment
- [ ] Model Drift Monitoring Dashboard
- [ ] Data Drift Alerts
- [ ] SHAP Explainability
- [ ] Batch Prediction API
- [ ] User Authentication
- [ ] Prediction History Dashboard
- [ ] Monitoring with Prometheus & Grafana
- [ ] Kubernetes Deployment
- [ ] AWS Cloud Deployment
- [ ] Model Registry Integration

---

# 🧪 Testing

Run all tests:

```bash
pytest
```

Run with verbose output:

```bash
pytest -v
```

---

# ⚡ Performance

The application is optimized for:

- Fast API response
- Low inference latency
- Lightweight prediction pipeline
- Efficient feature engineering
- Production-ready deployment

---

# 🤝 Contributing

Contributions are welcome.

To contribute:

1. Fork the repository
2. Create a new feature branch

```bash
git checkout -b feature-name
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push to GitHub

```bash
git push origin feature-name
```

5. Create a Pull Request

---

# 👨‍💻 Author

## Prasanna Deshmane

**Data Analyst | Data Scientist | Machine Learning Engineer**

📧 Email: *your-email@example.com*

💼 LinkedIn

https://www.linkedin.com/in/prasanna-deshmane-80a419205

🐙 GitHub

https://github.com/Prasanna99-rgb

---

# 🌐 Live Links

## 🚀 Live Application

https://shoppers-intent-mlops-1.onrender.com

---

## 🐳 Docker Hub

https://hub.docker.com/r/prasanna99rgb/shoppers-intent-mlops

---

## 💻 GitHub Repository

https://github.com/Prasanna99-rgb/shoppers-intent-mlops

---

# 📜 License

This project is licensed under the MIT License.

See the LICENSE file for more information.

---

# 🙏 Acknowledgements

Special thanks to:

- Scikit-Learn
- FastAPI
- XGBoost
- LightGBM
- MLflow
- Docker
- Render
- GitHub
- Python Community

for providing outstanding open-source tools that made this project possible.

---

# ⭐ Support

If you found this project useful:

⭐ Star this repository

🍴 Fork it

🛠️ Contribute

📢 Share it with others

---

<div align="center">

## Thank You for Visiting!

⭐ If you like this project, don't forget to give it a star!

Made with ❤️ by **Prasanna Deshmane**

</div>
