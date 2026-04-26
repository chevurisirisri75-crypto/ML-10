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

def PCA_fit(X, variance_threshold):
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    cov = np.dot(X_centered.T, X_centered) / (X_centered.shape[0] - 1)

    eigenvalues, eigenvectors = np.linalg.eig(cov)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    total = np.sum(eigenvalues)
    variance_sum = 0
    k = 0

    for i in range(len(eigenvalues)):
        variance_sum += eigenvalues[i]
        k += 1
        if variance_sum / total >= variance_threshold:
            break

    W = eigenvectors[:, :k]

    return W, mean
def PCA_transform(X, W, mean):
    return np.dot(X - mean, W)
X, y = load_data(r"C:\Users\chevu\Downloads\ML_FINAL_PROJECT\combined_eeg_dataset.csv")

X_train, X_test, y_train, y_test = train_test_split(X, y)

y_pred = knn(X_train, y_train, X_test)
acc_original = accuracy(y_test, y_pred)
W95, mean95 = PCA_fit(X_train, 0.95)

X_train_pca95 = PCA_transform(X_train, W95, mean95)
X_test_pca95 = PCA_transform(X_test, W95, mean95)

y_pred_pca95 = knn(X_train_pca95, y_train, X_test_pca95)
acc_pca95 = accuracy(y_test, y_pred_pca95)
print("Original Accuracy:", acc_original)
print("PCA (95%) Accuracy:", acc_pca95)
print("Original Features:", X.shape[1])
print("Reduced Features (95%):", X_train_pca95.shape[1])