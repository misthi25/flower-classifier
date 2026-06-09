

from dataset  import load_and_prepare_data
from model    import find_best_k, train_knn_model, predict_single_flower
from evaluate import evaluate_model, plot_error_rate


def print_banner():
    print("\n" + "=" * 55)
    print("  🌸  DECODELABS — IRIS FLOWER CLASSIFIER  🌸")
    print("       KNN-Based Supervised Learning Model")
    print("         Project 2 | Batch 2026")
    print("=" * 55 + "\n")


def interactive_prediction(model, scaler, class_names):
    """
    Lets the user type real flower measurements and get predictions.

    The user enters 4 numbers:
      sepal_length, sepal_width, petal_length, petal_width

    The model then votes among its K nearest neighbors and tells
    you which species the flower most likely belongs to.
    """
    print("=" * 55)
    print("🔮  INTERACTIVE FLOWER PREDICTOR")
    print("=" * 55)
    print("Enter measurements of a flower and I'll predict its species!\n")

    # Some sample flowers to help the user test
    print("📌 SAMPLE VALUES TO TRY:")
    print("   Setosa     → 5.1, 3.5, 1.4, 0.2")
    print("   Versicolor → 6.0, 2.9, 4.5, 1.5")
    print("   Virginica  → 6.5, 3.0, 5.5, 1.8\n")

    feature_labels = [
        ("Sepal Length (cm)", "the green leaf-like base"),
        ("Sepal Width  (cm)", "how wide the sepal is"),
        ("Petal Length (cm)", "the colorful flower petal"),
        ("Petal Width  (cm)", "how wide the petal is"),
    ]

    while True:
        print("-" * 55)
        measurements = []

        for i, (label, hint) in enumerate(feature_labels):
            while True:
                try:
                    val = float(input(f"   {label} ({hint}): "))
                    if val <= 0:
                        print("   ⚠️  Please enter a positive number!")
                        continue
                    measurements.append(val)
                    break
                except ValueError:
                    print("   ⚠️  Please enter a valid number (e.g., 5.1)")

        # Make the prediction
        predicted_class, probabilities, confidence = predict_single_flower(
            model, scaler, measurements, class_names
        )

        # Display result
        print("\n" + "─" * 55)
        print("🌸  PREDICTION RESULT")
        print("─" * 55)
        print(f"   Your measurements : {measurements}")
        print(f"   🏆 Predicted Species: {predicted_class.upper()}")
        print(f"   🎯 Confidence       : {confidence:.1f}%\n")

        print("   📊 Probability Breakdown:")
        for i, cls in enumerate(class_names):
            bar_len = int(probabilities[i] * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            marker = " ← predicted" if cls == predicted_class else ""
            print(f"   {cls:12s}: [{bar}] {probabilities[i]*100:.1f}%{marker}")

        print("─" * 55)

        # Ask to continue
        again = input("\n🔁 Predict another flower? (yes/no): ").strip().lower()
        if again not in ["yes", "y", "yeah", "yep"]:
            break

    print("\n✨ Thanks for using the Iris Classifier!")


def main():
    """
    Runs the full Project 2 pipeline:
    INPUT → PROCESS → OUTPUT
    (Iris data + Scaling) → (Split + KNN train) → (Confusion Matrix + F1)
    """
    print_banner()

    # ── PHASE 1: INPUT ─────────────────────────────────────
    print("📂 PHASE 1: Loading and Preparing Data...\n")
    X_train, X_test, y_train, y_test, scaler, feature_names, class_names = (
        load_and_prepare_data()
    )

    # ── PHASE 2: PROCESS ───────────────────────────────────
    print("⚙️  PHASE 2: Training the KNN Model...\n")

    # Find optimal K (the elbow method)
    best_k, error_rates = find_best_k(X_train, y_train, X_test, y_test)

    # Save the elbow curve plot
    plot_error_rate(error_rates, best_k)

    # Train the final model with best K
    model = train_knn_model(X_train, y_train, k=best_k)

    # ── PHASE 3: OUTPUT ────────────────────────────────────
    print("📈 PHASE 3: Evaluating Model Performance...\n")
    accuracy, f1 = evaluate_model(model, X_test, y_test, class_names)

    # Final summary
    print("=" * 55)
    print("🏆  FINAL SUMMARY")
    print("=" * 55)
    print(f"   Dataset     : Iris (150 samples, 3 classes, 4 features)")
    print(f"   Algorithm   : K-Nearest Neighbors (KNN)")
    print(f"   Best K      : {best_k}")
    print(f"   Train Split : 80% ({int(len(X_train))} samples)")
    print(f"   Test  Split : 20% ({int(len(X_test))} samples)")
    print(f"   Accuracy    : {accuracy*100:.2f}%")
    print(f"   F1 Score    : {f1:.4f}")
    print(f"\n   📁 Files saved:")
    print(f"      → confusion_matrix.png")
    print(f"      → elbow_curve.png")
    print("=" * 55 + "\n")

    # ── BONUS: Interactive Mode ─────────────────────────────
    print("🎮 Now let's test the model with your own flower measurements!\n")
    interactive_prediction(model, scaler, class_names)


if __name__ == "__main__":
    main()