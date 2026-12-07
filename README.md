# 📉 Customer Churn Predictor

A machine learning project that predicts whether a telecom customer will leave (churn), with a simple web app built using Streamlit.

## Problem
Telecom companies lose revenue when customers leave. If we can spot at-risk customers early, the company can offer them deals or better support before they go.

## Dataset
Telco Customer Churn dataset (7,043 customers, 21 columns). About 26.5% of customers churned, so the classes are imbalanced.

## What I Did
1. Cleaned the data (fixed `TotalCharges`, which was stored as text, and dropped the ID column)
2. Explored the data (see `notebooks/`)
3. Built a preprocessing pipeline (scaling + one-hot encoding)
4. Trained and compared Logistic Regression and Random Forest, using `class_weight="balanced"` to handle the imbalance
5. Saved the best model and built a web app on top of it

## Results (20% held-out test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| **Random Forest** | **0.751** | **0.520** | **0.786** | **0.626** | **0.842** |

Recall is high (about 79%), which matters here because missing a customer who is about to leave costs more than a false alarm.

![Confusion matrix](images/confusion_matrix.png)
![Feature importance](images/feature_importance.png)

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit

## How to Run
```bash
git clone https://github.com/<your-username>/customer-churn-predictor.git
cd customer-churn-predictor
pip install -r requirements.txt
python train.py          # trains the models and saves the best one
streamlit run app.py     # opens the web app
```

## Project Structure
```
├── app.py              # Streamlit web app
├── train.py            # training and evaluation script
├── data/               # dataset
├── models/             # saved model and metrics
├── images/             # result plots
└── notebooks/          # exploratory analysis notebook
```

## Future Improvements
- Try XGBoost / LightGBM and tune hyperparameters
- Deploy the app on Streamlit Community Cloud
- Add SHAP explanations for individual predictions

## Author
**Disha Choudhary** · B.Tech IT, VIT Vellore · [LinkedIn](https://www.linkedin.com/in/your-link)
