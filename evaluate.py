

import numpy as np
import matplotlib
matplotlib.use('Agg')   # Use non-interactive backend (works everywhere)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score
)


def evaluate_model(model, X_test, y_test, class_names):
    """
    Full evaluation of the trained model.

    THE CONFUSION MATRIX (PDF page 15) — explained simply:
    --------------------------------------------------------
    Imagine our model predicts flowers. The matrix shows:

                    PREDICTED
                 Setosa  Versi  Virgi
    ACTUAL  Setosa  [10]    [0]    [0]    ← got all setosa right!
           Versi    [0]    [9]    [1]    ← confused 1 versicolor as virginica
           Virgi    [0]    [0]   [10]   ← got all virginica right!

    The diagonal = correct predictions (TP)
    Off-diagonal = mistakes (FP or FN)

    PRECISION vs RECALL (PDF page 16 — Strategic Trade-offs):
    ---------------------------------------------------------
    PRECISION = "Of all the times I said Setosa, how often was I right?"
                → Trustworthiness. Like a spam filter — don't flag real emails!
                → Formula: TP / (TP + FP)

    RECALL    = "Of all actual Setosa flowers, how many did I catch?"
                → Sensitivity. Like a medical test — don't miss sick patients!
                → Formula: TP / (TP + FN)

    F1 SCORE  = Harmonic mean of Precision and Recall
                → Best of both worlds — punishes models that sacrifice one for the other
                → Formula: 2 × (Precision × Recall) / (Precision + Recall)
                → Score of 1.0 = perfect, 0.0 = worst possible

    Returns: accuracy, f1
    """

    # Get predictions
    y_pred = model.predict(X_test)

    # ── METRICS ───────────────────────────────────────────
    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred, average='weighted')
    cm       = confusion_matrix(y_test, y_pred)

    # ── PRINT REPORT ──────────────────────────────────────
    print("=" * 55)
    print("📊  MODEL EVALUATION REPORT")
    print("=" * 55)

    print(f"\n✅ Overall Accuracy : {accuracy*100:.2f}%")
    print(f"✅ Weighted F1 Score: {f1:.4f}  (1.0 = perfect)\n")

    print("📋 Per-Class Report:")
    print("-" * 55)
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        digits=4
    )
    print(report)

    # ── DECODE THE CONFUSION MATRIX ───────────────────────
    print("🔍 Confusion Matrix (decoded):")
    print("-" * 55)
    for i, actual_class in enumerate(class_names):
        for j, pred_class in enumerate(class_names):
            count = cm[i][j]
            if i == j and count > 0:
                print(f"   ✅ Correctly classified {count} '{actual_class}' flowers")
            elif count > 0:
                print(f"   ❌ Misclassified {count} '{actual_class}' as '{pred_class}'")
    print()

    # ── PLOT CONFUSION MATRIX ─────────────────────────────
    plot_confusion_matrix(cm, class_names)

    return accuracy, f1


def plot_confusion_matrix(cm, class_names):
    """
    Draws a color-coded confusion matrix heatmap and saves it.

    The DIAGONAL = correct predictions (we want these HIGH)
    OFF-DIAGONAL = mistakes (we want these LOW/ZERO)

    Color: darker = more predictions landed there
    """
    plt.figure(figsize=(8, 6))

    # annot=True    → shows numbers inside each cell
    # fmt='d'       → format as integer
    # cmap          → color scheme (Blues = light to dark blue)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor='gray',
        cbar_kws={'label': 'Count'}
    )

    plt.title('Confusion Matrix — KNN Iris Classifier', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Actual Species (True Label)',  fontsize=11)
    plt.xlabel('Predicted Species',            fontsize=11)
    plt.xticks(rotation=30, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("🖼️  Confusion matrix saved as 'confusion_matrix.png'\n")


def plot_error_rate(error_rates, best_k, k_range=range(1, 21)):
    """
    Draws the Elbow Curve — shows how error rate changes with K.
    The ELBOW = the sweet spot for K (lowest error).
    """
    plt.figure(figsize=(10, 5))
    plt.plot(
        list(k_range), error_rates,
        color='steelblue', linewidth=2,
        marker='o', markersize=6, markerfacecolor='white', markeredgewidth=2
    )

    # Highlight the best K
    best_error = error_rates[best_k - 1]
    plt.scatter([best_k], [best_error], color='red', s=150, zorder=5, label=f'Best K={best_k}')
    plt.annotate(
        f'  Best K={best_k}\n  Error={best_error:.2f}',
        xy=(best_k, best_error),
        fontsize=10, color='red'
    )

    plt.title('The Elbow Curve — KNN Error Rate vs K Value',
              fontsize=13, fontweight='bold')
    plt.xlabel('K Value (Number of Neighbors)', fontsize=11)
    plt.ylabel('Error Rate (fraction wrong)',    fontsize=11)
    plt.xticks(list(k_range))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('elbow_curve.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("🖼️  Elbow curve saved as 'elbow_curve.png'\n")