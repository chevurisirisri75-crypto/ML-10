import numpy as np
import matplotlib.pyplot as plt

def load_data(file):
    data = np.genfromtxt(file, delimiter=',', skip_header=1)
    data = data[~np.isnan(data).any(axis=1)]
    return data[:, :-1]

X = load_data("combined_eeg_dataset.csv")

def corr_matrix(X):
    n = X.shape[1]
    C = np.zeros((n,n))

    for i in range(n):
        for j in range(n):
            xi, xj = X[:,i], X[:,j]
            mi, mj = np.mean(xi), np.mean(xj)

            num = np.sum((xi-mi)*(xj-mj))
            den = np.sqrt(np.sum((xi-mi)**2)*np.sum((xj-mj)**2))

            C[i][j] = 0 if den==0 else num/den

    return C

C = corr_matrix(X)

plt.imshow(C, cmap='coolwarm')
plt.colorbar()
plt.title("EEG Correlation Heatmap")
plt.show()