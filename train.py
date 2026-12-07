"""Train churn models, compare them, and save the best one."""
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# 1. Load and clean data
df = pd.read_csv("data/Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)  # new customers (tenure 0) have no charges yet
df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)

X = df.drop(columns=["Churn"])
y = df["Churn"]

numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# 2. Split (stratify keeps the churn ratio the same in train and test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# 3. Preprocessing: scale numbers, one-hot encode categories
preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1),
}

# 4. Train and compare
results, fitted = {}, {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    results[name] = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    fitted[name] = pipe
    print(name, results[name])

# 5. Save best model (by ROC-AUC) and metrics
best_name = max(results, key=lambda n: results[n]["roc_auc"])
best = fitted[best_name]
joblib.dump(best, "models/churn_model.joblib")
with open("models/metrics.json", "w") as f:
    json.dump({"best_model": best_name, "results": results}, f, indent=2)
print("Best model:", best_name)

# 6. Plots
ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("images/confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

names = best.named_steps["prep"].get_feature_names_out()
model = best.named_steps["model"]
imp = model.feature_importances_ if hasattr(model, "feature_importances_") else abs(model.coef_[0])
top = pd.Series(imp, index=names).sort_values().tail(10)
top.plot(kind="barh", figsize=(7, 4), title="Top 10 factors behind churn")
plt.savefig("images/feature_importance.png", dpi=120, bbox_inches="tight")
plt.close()
