# Backorder Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Flask](https://img.shields.io/badge/Flask-2.0-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Project Overview
This project predicts whether a product will go on **backorder** based on inventory and sales metrics. It helps businesses optimize supply chains and reduce stockouts.

The solution includes:
2. **Data Processing**: Techniques to handle missing values and class imbalance (SMOTE, ADASYN).
3. **Machine Learning**: Random Forest and XGBoost models for classification.
4. **Web Interface**:
   - **Flask App**: REST API & Web UI.
   - **Streamlit App**: Interactive Dashboard for batch predictions.

## 📂 Directory Structure
The project is organized for clarity and scalability:

```
├── notebooks/          # Data analysis & experiments
├── flask_app/          # Flask web application
│   ├── application.py  # App entry point
│   ├── templates/      # HTML templates
│   └── static/         # CSS/Images
├── streamlit_app/      # Streamlit dashboard
│   └── app.py          # Dashboard entry point
├── training/           # Model training scripts
│   └── model.py        # Train and save model
├── utils/              # Shared utility scripts
│   └── inference.py    # Prediction logic
├── models/             # Trained models (model.pkl)
├── data/               # Datasets
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
```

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

2. **Set up Virtual Environment:**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### 🧠 Training (Required First Step)
Before running the apps, you must train the model so `model.pkl` is generated in `models/`.
1. Ensure `cleaned_data.csv` is in the `data/` directory.
2. Run the training script:
   ```bash
   cd training
   python model.py
   cd ..
   ```
   This will save `model.pkl` to the `models/` directory.

---

## 🖥️ Usage

### Option 1: Flask Application
Run the web server:
```bash
python flask_app/application.py
```
Visit `http://127.0.0.1:5000/`.

### Option 2: Streamlit Dashboard
Run the analytics dashboard:
```bash
streamlit run streamlit_app/app.py
```
The app will launch in your browser automatically.

## 📊 Model Details
- **Algorithms**: Random Forest (Best), XGBoost, Decision Tree.
- **Metrics**: Accuracy, Precision, Recall, AUC-ROC.
- **Handling Imbalance**: Uses SMOTE to balance the dataset.

## 🤝 Contribution
Fork, fix, and submit a PR!

## 📜 License
MIT License.
