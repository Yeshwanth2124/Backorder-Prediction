# Backorder Prediction System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Flask](https://img.shields.io/badge/Flask-2.0-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Overview

The **Backorder Prediction System** is a machine learning–based solution that predicts whether a product is likely to go into backorder based on inventory, sales, and supply chain–related attributes.

This project helps businesses:
- Reduce stockouts
- Improve inventory planning
- Make data-driven supply chain decisions

The solution includes data preprocessing, class imbalance handling, model training, and two user-friendly interfaces (**Flask** & **Streamlit**).

## ✨ Key Features

- 📊 **Advanced data preprocessing & feature engineering**
- ⚖️ **Handles class imbalance** using SMOTE & ADASYN
- 🤖 **Multiple ML models** with hyperparameter tuning
- 🌐 **Flask-based web application**
- 📈 **Streamlit-based interactive dashboard**
- 📦 **Modular & scalable project structure**

## �️ Project Structure

```bash
Backorder-Prediction/
│
├── notebooks/              # Exploratory data analysis & experiments
├── data/                   # Datasets (cleaned_data.csv)
├── models/                 # Trained model files (model.pkl)
├── training/               # Model training scripts
│   └── model.py
├── utils/                  # Shared inference & helper logic
│   └── inference.py
├── flask_app/              # Flask web application
│   ├── application.py
│   ├── templates/
│   └── static/
├── streamlit_app/          # Streamlit dashboard
│   └── app.py
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## 🧠 Machine Learning Workflow

### 1️⃣ Data Preparation
- Combined training and test datasets for robust validation.
- Encoded binary variables as 0/1.
- Dropped non-informative columns (e.g., `sku`).

### 2️⃣ Handling Class Imbalance
Used **Imbalanced-Learn (imblearn)** techniques:
- **Oversampling**: SMOTE, ADASYN
- **Undersampling**: NearMiss, Tomek Links, Cluster Centroids, Neighbourhood Cleaning Rule

### 3️⃣ Feature Engineering
- **Median imputation** for missing values.
- **Log transformation + normalization** for skewed data.
- **Robust Scaler** for outlier handling.

### 4️⃣ Model Building & Tuning
**Models used:**
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Gaussian Naive Bayes
- XGBoost

**Hyperparameter tuning:**
- GridSearchCV (Decision Tree)
- RandomizedSearchCV (Random Forest & XGBoost)
- Cross-validation (KNN & Naive Bayes)

### 5️⃣ Model Evaluation
- Accuracy
- Precision
- Recall
- AUC-ROC
- Confusion Matrix visualization

> 📌 **Random Forest** performed best overall based on precision, recall, and AUC-ROC.

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Yeshwanth2124/Backorder-Prediction.git
   cd Backorder-Prediction
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### 🧠 Train the Model (Mandatory)
Before running the application, train the model:

1. Ensure `cleaned_data.csv` exists inside the `data/` folder.
2. Run the training script:
   ```bash
   cd training
   python model.py
   cd ..
   ```
   This will generate `model.pkl` inside the `models/` directory.

## 🖥️ Running the Applications

### Option 1️⃣ Flask Web App
Run the web server:
```bash
python flask_app/application.py
```
Open browser: [http://127.0.0.1:5000/](http://127.0.0.1:5000/)

### Option 2️⃣ Streamlit Dashboard
Run the analytics dashboard:
```bash
streamlit run streamlit_app/app.py
```
The dashboard will open automatically in your browser.

## 📊 Use Cases
- Supply chain risk analysis
- Inventory demand forecasting
- Backorder risk detection
- Decision support for procurement teams

## 🤝 Contributions
Contributions are welcome!
1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Submit a pull request.

## � Author

**Yeshwanth Goud**

*Data Scientist | Full Stack & ML Enthusiast*
