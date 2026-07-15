import numpy as np
import numpy.linalg as la
import scipy.stats as st
from sklearn.decomposition import PCA
import os

wvl = np.arange(400, 2401, 10)
R = np.genfromtxt(r'input training csv dir',
                  delimiter=',',
                  skip_header=1,
                  encoding='utf-8')  # Specify UTF-8 encoding
m, l = R.shape

# Modified to extract 4 feature vectors
n_features = 4  # New definition for number of features
V = np.full([n_features, l], np.nan)  # Modified to 4 features


# Original feature extraction process (extended to 4 times)
def extract_feature(X, wvl, left, right, feature_idx):
    dX = X - X.mean(0)
    pca = PCA(n_components=10)
    pca.fit(dX)

    S = X[:, (wvl >= left) & (wvl <= right)].mean(axis=1)
    temp = np.array([X[alf] * S[alf] for alf in range(m)])
    F = temp.mean(axis=0) / (S ** 2).mean()
    phi = F / F[(wvl >= left) & (wvl <= right)].mean()
    XX = np.dot(S.reshape(-1, 1), phi.reshape(1, -1))
    V[feature_idx] = phi
    return X - XX


# Define 4 band ranges (example values, adjust according to actual needs)
band_ranges = [
    (2380, 2500), (1220, 1320), (540, 570), (800, 900)  
]

X = R.copy()
for i, (left, right) in enumerate(band_ranges[:n_features]):
    X = extract_feature(X, wvl, left, right, i)

# Normalize feature vectors
for i in range(n_features):
    V[i] /= np.abs(V[i]).max()

# Save results - directly specify the CSV file path
output_file = r'output SV csv dir'
os.makedirs(os.path.dirname(output_file), exist_ok=True)  # Create directory if needed

np.savetxt(output_file, V, delimiter=',', fmt='%10.5f')  # Save as CSV format