

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_and_prepare_data():
    """
    Loads the Iris dataset and prepares it for training.

    This function does 4 things:
    1. Loads raw data
    2. Shows you what it looks like (exploration)
    3. Scales the features (THE GATEKEEPER RULE from your PDF!)
    4. Splits into train/test sets (80% train, 20% test)

    Returns: X_train, X_test, y_train, y_test, scaler, feature_names, class_names
    """
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names   # ['sepal length', 'sepal width', ...]
    class_names   = iris.target_names    # ['setosa', 'versicolor', 'virginica']
    print("=" * 55)
    print("📊  IRIS DATASET — EXPLORATION REPORT")
    print("=" * 55)
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = [class_names[label] for label in y]

    print(f"\n📐 Dataset Shape : {X.shape[0]} samples × {X.shape[1]} features")
    print(f"🌸 Classes       : {list(class_names)}")
    print(f"🔢 Samples/Class : {50} each (perfectly balanced!)\n")

    print("📋 First 5 rows of the dataset:")
    print(df.head().to_string(index=False))

    print("\n📈 Basic Statistics (min, max, mean):")
    print(df.describe().round(2).to_string())

    scaler = StandardScaler()

  

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        shuffle=True,
        stratify=y        # ensures each class appears proportionally in both sets
    )

    X_train_scaled = scaler.fit_transform(X_train)   # learns mean/std from train
    X_test_scaled  = scaler.transform(X_test)        # applies same mean/std to test

    print(f"\n✂️  Data Split Complete!")
    print(f"   Training samples : {len(X_train)} (80%)")
    print(f"   Testing  samples : {len(X_test)}  (20%)")
    print(f"\n⚖️  Feature Scaling Applied (StandardScaler)")
    print(f"   Before scaling — Sepal Length mean: {X_train[:, 0].mean():.2f}")
    print(f"   After  scaling — Sepal Length mean: {X_train_scaled[:, 0].mean():.4f} (≈ 0)")
    print("=" * 55 + "\n")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names, class_names