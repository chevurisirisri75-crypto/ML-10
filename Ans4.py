import numpy as np

def load_data(filename):
    data = np.genfromtxt(filename, delimiter=',', skip_header=1)

    # remove NaN rows
    data = data[~np.isnan(data).any(axis=1)]

    X = data[:, :-1]
    y = data[:, -1]

    return X, y

def train_test_split(X, y, ratio=0.8):
    n = len(X)
    idx = np.arange(n)
    np.random.shuffle(idx)

    split = int(n * ratio)

    train_idx = idx[:split]
    test_idx = idx[split:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)
def knn(X_train, y_train, X_test, k=3):
    predictions = []

    for test in X_test:
        distances = np.sqrt(np.sum((X_train - test)**2, axis=1))
        idx = np.argsort(distances)[:k]
        labels = y_train[idx]

        values, counts = np.unique(labels, return_counts=True)
        pred = values[np.argmax(counts)]
        predictions.append(pred)

    return np.array(predictions)
def forward_selection(X, y, num_features):
    selected = []
    remaining = list(range(X.shape[1]))

    for _ in range(num_features):
        best_feature = None
        best_accuracy = 0

        for f in remaining:
            temp_features = selected + [f]
            X_temp = X[:, temp_features]

            X_train, X_test, y_train, y_test = train_test_split(X_temp, y)

            y_pred = knn(X_train, y_train, X_test)
            acc = accuracy(y_test, y_pred)

            if acc > best_accuracy:
                best_accuracy = acc
                best_feature = f

        selected.append(best_feature)
        remaining.remove(best_feature)

    return selected
X, y = load_data(r"C:\Users\chevu\Downloads\ML_FINAL_PROJECT\combined_eeg_dataset.csv")
selected_features = forward_selection(X, y, 5)
X_selected = X[:, selected_features]

X_train, X_test, y_train, y_test = train_test_split(X_selected, y)

y_pred = knn(X_train, y_train, X_test)
acc_sfs = accuracy(y_test, y_pred)
print("Selected Feature Indices:", selected_features)
print("Accuracy using Selected Features:", acc_sfs)
print("Original Features:", X.shape[1])
print("Reduced Features:", len(selected_features))