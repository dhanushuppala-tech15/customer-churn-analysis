import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import roc_curve, auc

# Automatically create outputs folder
os.makedirs("outputs", exist_ok=True)

def plot_churn_distribution(df):
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Distribution")
    plt.savefig("outputs/churn_distribution.png")
    plt.close()


def plot_feature_importance(model, X):
    import pandas as pd

    importance = model.feature_importances_
    features = pd.Series(importance, index=X.columns)
    features.sort_values(ascending=False).head(10).plot(kind="barh")
    plt.title("Top 10 Important Features")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png")
    plt.close()


def plot_confusion_matrix(cm):
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()


def plot_roc_curve(y_test, y_prob):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1])
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png")
    plt.close()