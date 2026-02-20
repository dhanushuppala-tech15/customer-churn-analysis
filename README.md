# Customer Churn Prediction & Retention Analysis

## 📌 Objective
Predict telecom customer churn and improve retention strategy using machine learning.

---

## 🛠 Tech Stack
- Python
- Pandas
- Scikit-learn
- Matplotlib / Seaborn
- Joblib

---

## 📊 Business Problem
Customer churn reduces revenue. The goal is to identify high-risk customers early so retention campaigns can be targeted effectively.

---

## ⚙️ Approach
1. Data Cleaning & Preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature Encoding
4. Random Forest Model Training
5. Threshold Optimization (0.5 → 0.35)
6. Performance Evaluation (ROC-AUC, Confusion Matrix)

---

## 📈 Model Performance
- Accuracy: 76%
- ROC-AUC: 0.81
- Churn Recall: Improved from 48% → 67%

---

## 📊 Visual Outputs
- Churn Distribution
- Feature Importance
- Confusion Matrix
- ROC Curve

All saved inside `outputs/` directory.

---

## 💡 Business Insight
Lowering the decision threshold increased churn detection significantly, aligning the model with real-world retention strategy where missing churn customers has higher cost than false positives.

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
python main.py