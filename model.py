import numpy as np
from sklearn.neighbors import KNeighborsClassifier


def find_best_k(X_train, y_train, X_test, y_test, k_range=range(1, 21)):
    """
    THE ELBOW METHOD — Finding the Optimal K
    (from your PDF page 12: "Tuning the Engine")

    The Goldilocks Problem:
    -----------------------
    K=1  → Too specific! Memorizes training data, fails on new data (OVERFITTING)
            Like a student who only memorizes exact exam questions.

    K=100 → Too generic! Considers too many neighbors, loses precision (UNDERFITTING)
            Like asking everyone in the city which neighborhood you're in.

    K=5~7 → Just right! The "Elbow" — minimum error rate.

    This function tries ALL K values from 1 to 20,
    finds which one gives the LOWEST error on test data,
    and returns that as the best K.

    Returns: best_k (int), error_rates (list)
    """
    error_rates = []

    print("🔍 Finding optimal K value...")
    print("-" * 40)

    for k in k_range:
        # Create and train a KNN model with this K
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)

        # Predict on test set
        predictions = knn.predict(X_test)

        # Error rate = fraction of WRONG predictions
        # np.mean(predictions != y_test) calculates the proportion of mismatches
        error = np.mean(predictions != y_test)
        error_rates.append(error)

        status = "  ← best so far!" if error == min(error_rates) else ""
        print(f"   K={k:2d}  Error Rate: {error:.4f}  ({error*100:.1f}% wrong){status}")

    # The best K has the MINIMUM error rate
    best_k = k_range[np.argmin(error_rates)]

    print(f"\n✅ Best K = {best_k} (Error Rate: {min(error_rates)*100:.1f}%)")
    print("-" * 40 + "\n")

    return best_k, error_rates


def train_knn_model(X_train, y_train, k=5):
    """
    Trains the KNN model.

    THE 3-LINE MAGIC (from your PDF page 13):
    ------------------------------------------
    Line 1: model = KNeighborsClassifier(n_neighbors=5)
            → BUILD THE FRAME: create an empty KNN model
              n_neighbors=5 means "look at 5 nearest neighbors"

    Line 2: model.fit(X_train, y_train)
            → MEMORIZE THE MAP: show the model all training examples
              KNN doesn't actually "learn" formulas — it just STORES
              all training points and their labels in memory!
              (That's why it's called a "lazy learner")

    Line 3: predictions = model.predict(X_test)
            → APPLY THE LOGIC: for each new point, find K neighbors,
              take a majority vote, return the predicted label.

    X_train: scaled training features (120 × 4 array)
    y_train: training labels (120 values: 0, 1, or 2)
    k:       number of neighbors to consider

    Returns: trained KNN model
    """
    print(f"🤖 Training KNN Classifier with K={k}...")

    # INSTANTIATE: create the model object
    model = KNeighborsClassifier(
        n_neighbors=k,
        metric='euclidean',   # use Euclidean distance to measure "closeness"
        weights='uniform'     # all K neighbors get equal vote
    )

    # FIT: "train" the model (for KNN, this just stores the training data)
    model.fit(X_train, y_train)

    print(f"✅ Model trained! Stored {len(X_train)} training samples in memory.")
    print(f"   Algorithm : K-Nearest Neighbors")
    print(f"   K value   : {k} neighbors")
    print(f"   Distance  : Euclidean\n")

    return model


def predict_single_flower(model, scaler, measurements, class_names):
    """
    Predicts the species of ONE new flower.

    measurements: list of 4 values [sepal_len, sepal_wid, petal_len, petal_wid]
    Returns: predicted class name and probabilities
    """
    # Reshape to 2D array (sklearn expects shape (1, 4), not (4,))
    sample = np.array(measurements).reshape(1, -1)

    # IMPORTANT: scale with the SAME scaler used during training!
    sample_scaled = scaler.transform(sample)

    # Predict the class (returns an array like [0], [1], or [2])
    prediction = model.predict(sample_scaled)
    probabilities = model.predict_proba(sample_scaled)[0]

    predicted_class = class_names[prediction[0]]
    confidence = probabilities[prediction[0]] * 100

    return predicted_class, probabilities, confidence
