
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import pandas as pd
import numpy as np
from pathlib import Path
import cv2
from skimage.feature import hog
# from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
     accuracy_score, classification_report, confusion_matrix, roc_curve, roc_auc_score, average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight

from sklearn.preprocessing import label_binarize


from sklearn.utils import shuffle

import joblib
import json
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import precision_recall_curve


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path('/home/hstevens/SHBT_MiniProj_1')
DATA_DIR = Path(BASE_DIR / "data" / "split_data")
CLASSES = sorted([d.name for d in (DATA_DIR / 'train').iterdir()])
RESULTS_DIR = BASE_DIR / "results"


def get_dataloaders(img_size=224, batch_size=128, use_aug=False):
    norm = transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])

    if use_aug:
        train_tfms = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            norm
        ])
    else:
        train_tfms = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            norm
        ])

    val_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm
    ])

    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tfms)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=val_tfms)
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=val_tfms)

    return {
        "train": DataLoader(train_ds, batch_size=batch_size,
                            shuffle=True, num_workers=4, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=batch_size,
                          shuffle=False, num_workers=4, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=batch_size,
                           shuffle=False, num_workers=4, pin_memory=True),
        "classes": train_ds.classes,
        "train_targets": train_ds.targets
    }



def get_model(model_name, num_classes, freeze_backbone=True):
    if model_name == "resnet":
        model = models.resnet18(weights="DEFAULT")
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            for name, param in model.named_parameters():
                if not name.startswith("fc"):
                    param.requires_grad = False
        return model

    if model_name == "vit":
        model = models.vit_b_16(weights="DEFAULT")
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            for name, param in model.named_parameters():
                if not name.startswith("heads.head"):
                    param.requires_grad = False
        return model

    if model_name == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    raise ValueError("Unknown model name")


def train_model(model_name, epochs=10, img_size=224,
                use_aug=True, opt_name="adam", freeze=False):

    run_id = f"{model_name}_sz{img_size}_aug{int(use_aug)}_{opt_name}_freeze{int(freeze)}"
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(exist_ok=True)
    print(f"Starting run: {run_id}")
    print("Loading data...")
    loaders = get_dataloaders(img_size, use_aug=use_aug)
    num_classes = len(loaders["classes"])
    print("Initializing model...")
    model = get_model(model_name, num_classes, freeze_backbone=freeze).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]

    if opt_name == "adam":
        optimizer = optim.Adam(params, lr=1e-4 if freeze else 1e-3)
    else:
        optimizer = optim.SGD(params, lr=0.01, momentum=0.9)

    # criterion = nn.CrossEntropyLoss()
    # Compute class weights
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=loaders["train"].dataset.targets
    )

    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    history = []

    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0
    best_model_path = run_dir / "best_model.pth"

    print("Starting training...")
    for epoch in range(epochs):
        # print(f"Epoch {epoch+1}/{epochs}")
        # print("-" * 30)
        model.train()

        train_loss, train_corr = 0.0, 0
        for X, y in tqdm(loaders["train"]):
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X.size(0)
            train_corr += (out.argmax(1) == y).sum().item()

        model.eval()
        val_loss, val_corr = 0.0, 0

        with torch.no_grad():
            for X, y in loaders["val"]:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                val_loss += criterion(out, y).item() * X.size(0)
                val_corr += (out.argmax(1) == y).sum().item()

        stats = {
            "epoch": epoch + 1,
            "train_loss": train_loss / len(loaders["train"].dataset),
            "train_acc": train_corr / len(loaders["train"].dataset),
            "val_loss": val_loss / len(loaders["val"].dataset),
            "val_acc": val_corr / len(loaders["val"].dataset)
        }

        history.append(stats)

        print(
            f"Ep {stats['epoch']}: "
            f"Tr_Acc={stats['train_acc']:.3f} | "
            f"Val_Acc={stats['val_acc']:.3f} | "
            f"Val_Loss={stats['val_loss']:.3f}"
        )

        # Early stopping logic
        if stats["val_loss"] < best_val_loss:
            best_val_loss = stats["val_loss"]
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    pd.DataFrame(history).to_csv(run_dir / "training_log.csv", index=False)
    return best_model_path, loaders["classes"], img_size, run_id


def run_inference(model, loader, topk=(1, 5)):
    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []
    topk_correct = {k: 0 for k in topk}

    with torch.no_grad():
        for X, y in tqdm(loader):
            X, y = X.to(DEVICE), y.to(DEVICE)
            out = model(X)

            probs = torch.softmax(out, dim=1)
            _, preds = torch.max(out, 1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

            for k in topk:
                _, topk_preds = probs.topk(k, dim=1)
                match = topk_preds.eq(y.view(-1, 1))
                topk_correct[k] += match.sum().item()

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.vstack(all_probs),
        topk_correct
    )


def compute_classification_metrics(labels, preds, classes):
    acc = accuracy_score(labels, preds)

    cm = confusion_matrix(labels, preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    report = classification_report(
        labels,
        preds,
        target_names=classes,
        output_dict=True
    )

    return acc, cm, per_class_acc, report


def compute_roc_pr_metrics(labels, probs, num_classes):
    y_bin = label_binarize(labels,
                           classes=np.arange(num_classes))

    auroc_macro = roc_auc_score(
        y_bin, probs,
        average="macro",
        multi_class="ovr"
    )

    auroc_weighted = roc_auc_score(
        y_bin, probs,
        average="weighted",
        multi_class="ovr"
    )

    aupr_macro = average_precision_score(
        y_bin, probs,
        average="macro"
    )

    aupr_weighted = average_precision_score(
        y_bin, probs,
        average="weighted"
    )

    return auroc_macro, auroc_weighted, aupr_macro, aupr_weighted


def plot_confusion_matrix(cm, classes, filename):
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, xticklabels=classes,
                yticklabels=classes, cmap="viridis")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def plot_roc_curves(labels, probs, num_classes, filename):
    y_bin = label_binarize(labels,
                           classes=np.arange(num_classes))

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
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
    y_bin = label_binarize(labels,
                           classes=np.arange(num_classes))

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(
            y_bin[:, i], probs[:, i]
        )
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


def evaluate_model(model_name, checkpoint_path, classes,
                   img_size=224, topk=(1, 5),
                   save_plots=True, outdir="evaluation_outputs"):

    os.makedirs(outdir, exist_ok=True)

    loaders = get_dataloaders(img_size, use_aug=False)
    num_classes = len(classes)

    model = get_model(model_name, num_classes,
                      freeze_backbone=False).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path))

    labels, preds, probs, topk_correct = run_inference(
        model, loaders["test"], topk
    )

    dataset_size = len(loaders["test"].dataset)
    topk_acc = {k: topk_correct[k] / dataset_size for k in topk}

    acc, cm, per_class_acc, report = compute_classification_metrics(
        labels, preds, classes
    )

    auroc_macro, auroc_weighted, aupr_macro, aupr_weighted = \
        compute_roc_pr_metrics(labels, probs, num_classes)

    if save_plots:
        plot_confusion_matrix(
            cm, classes,
            filename=Path(outdir) / "confusion_matrix.png"
        )
        plot_roc_curves(
            labels, probs, num_classes,
            filename=Path(outdir) / "roc_curves.png"
        )
        plot_pr_curves(
            labels, probs, num_classes,
            filename=Path(outdir) / "pr_curves.png"
        )

    np.savetxt(
        Path(outdir) / "confusion_matrix.csv",
        cm, delimiter=",", fmt="%d"
    )

    results = {
        "accuracy": acc,
        "topk_accuracy": topk_acc,
        "per_class_accuracy": dict(zip(classes, per_class_acc)),
        "classification_report": report,
        "auroc_macro": auroc_macro,
        "auroc_weighted": auroc_weighted,
        "aupr_macro": aupr_macro,
        "aupr_weighted": aupr_weighted
    }

    save_evaluation_report(
        results,
        classes,
        filepath=Path(outdir) / "evaluation_report.txt"
    )

    return results