from sklearn.metrics import (
    roc_auc_score,
    log_loss,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)


def compute_classification_metrics(y_true: list, y_pred_proba: list, y_pred_binary: list) -> dict:
    return {
        "ROC-AUC": roc_auc_score(y_true, y_pred_proba),
        "Log Loss": log_loss(y_true, y_pred_proba),
        "F1": f1_score(y_true, y_pred_binary),
        "Precision": precision_score(y_true, y_pred_binary),
        "Recall": recall_score(y_true, y_pred_binary),
        "Accuracy": accuracy_score(y_true, y_pred_binary),
    }
