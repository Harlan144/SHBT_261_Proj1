# utils.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, 
    roc_curve, roc_auc_score, average_precision_score, precision_recall_curve
)
from sklearn.preprocessing import label_binarize

def get_classes(data_dir):
    """Returns sorted list of class names from the train directory."""
    return sorted([d.name for d in (Path(data_dir) / 'train').iterdir()])

def compute_classification_metrics(labels, preds, classes):
    acc = accuracy_score(labels, preds)
    cm = confusion_matrix(labels, preds)
    
    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
        per_class_acc = np.nan_to_num(per_class_acc)

    report = classification_report(
        labels,
        preds,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )
    return acc, cm, per_class_acc, report

def compute_roc_pr_metrics(labels, probs, num_classes):
    """
    Computes AUROC and AUPR.
    Note: 'probs' must be shape (N_samples, N_classes)
    """
    y_bin = label_binarize(labels, classes=np.arange(num_classes))

    # Handle cases where not all classes are present in the subset
    try:
        auroc_macro = roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
        auroc_weighted = roc_auc_score(y_bin, probs, average="weighted", multi_class="ovr")
    except ValueError:
        auroc_macro = 0.0
        auroc_weighted = 0.0

    try:
        aupr_macro = average_precision_score(y_bin, probs, average="macro")
        aupr_weighted = average_precision_score(y_bin, probs, average="weighted")
    except ValueError:
        aupr_macro = 0.0
        aupr_weighted = 0.0

    return auroc_macro, auroc_weighted, aupr_macro, aupr_weighted

def compute_topk_accuracy(labels, probs, k_list=(1, 5)):
    """
    Computes top-k accuracy for numpy arrays.
    """
    topk_results = {}
    # Get indices of top k probabilities
    # argsort sorts ascending, so we take last k and reverse
    sorted_indices = np.argsort(probs, axis=1)[:, ::-1] 
    
    for k in k_list:
        if k > probs.shape[1]:
            topk_results[k] = 1.0 # If k > num_classes, acc is 100%
            continue
            
        top_k_preds = sorted_indices[:, :k]
        # Check if true label is in the top k predictions
        hits = np.any(top_k_preds == labels[:, None], axis=1)
        topk_results[k] = np.mean(hits)
        
    return topk_results

def plot_confusion_matrix(cm, classes, filename):
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, xticklabels=classes, yticklabels=classes, cmap="viridis")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_roc_curves(labels, probs, num_classes, filename):
    y_bin = label_binarize(labels, classes=np.arange(num_classes))
    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        if np.sum(y_bin[:, i]) > 0: # Only plot if class exists in targets
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            plt.plot(fpr, tpr, alpha=0.3)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC Curves")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_pr_curves(labels, probs, num_classes, filename):
    y_bin = label_binarize(labels, classes=np.arange(num_classes))
    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        if np.sum(y_bin[:, i]) > 0:
            precision, recall, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
            plt.plot(recall, precision, alpha=0.3)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def save_evaluation_report(results, classes, filepath):
    with open(filepath, "w") as f:
        f.write("=== Overall Metrics ===\n")
        f.write(f"Accuracy: {results['accuracy']:.4f}\n\n")

        f.write("=== Top-k Accuracy ===\n")
        for k, v in results["topk_accuracy"].items():
            f.write(f"Top-{k}: {v:.4f}\n")
        f.write("\n")

        f.write("=== AUROC / AUPR ===\n")
        f.write(f"AUROC (Macro): {results['auroc_macro']:.4f}\n")
        f.write(f"AUROC (Weighted): {results['auroc_weighted']:.4f}\n")
        f.write(f"AUPR (Macro): {results['aupr_macro']:.4f}\n")
        f.write(f"AUPR (Weighted): {results['aupr_weighted']:.4f}\n\n")

        f.write("=== Per-Class Accuracy ===\n")
        for cls, acc in results["per_class_accuracy"].items():
            f.write(f"{cls}: {acc:.4f}\n")
        f.write("\n")

        f.write("=== Classification Report ===\n")
        for cls in classes:
            if cls in results["classification_report"]:
                m = results["classification_report"][cls]
                f.write(
                    f"{cls} | "
                    f"P: {m['precision']:.4f} | "
                    f"R: {m['recall']:.4f} | "
                    f"F1: {m['f1-score']:.4f} | "
                    f"Support: {m['support']}\n"
                )