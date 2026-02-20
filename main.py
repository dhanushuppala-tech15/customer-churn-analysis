from src.data_preprocessing import load_data, clean_data, encode_data
from src.model_training import train_model
from src.eda import (
    plot_churn_distribution,
    plot_feature_importance,
    plot_confusion_matrix,
    plot_roc_curve
)


def main():
    # Load and clean data
    df = load_data("data/customer_churn.csv")
    df = clean_data(df)

    # Initial EDA
    plot_churn_distribution(df)

    # Encode categorical variables
    df = encode_data(df)

    # Split features and target
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Train model
    model, accuracy, report, roc_auc, cm, y_test, y_prob = train_model(X, y)

    # Print metrics
    print("\n===== Model Performance =====")
    print("Model Accuracy:", accuracy)
    print("ROC-AUC Score:", roc_auc)
    print("\nClassification Report:\n", report)
    print("Confusion Matrix:\n", cm)

    # Visualizations
    plot_feature_importance(model, X)
    plot_confusion_matrix(cm)
    plot_roc_curve(y_test, y_prob)

    print("\nAll visualizations saved inside 'outputs/' folder.")


if __name__ == "__main__":
    main()