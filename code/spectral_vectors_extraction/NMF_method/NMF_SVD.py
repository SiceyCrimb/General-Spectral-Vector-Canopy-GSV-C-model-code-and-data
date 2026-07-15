import numpy as np
import numpy.linalg as la
import pandas as pd
import os
from sklearn.decomposition import NMF
import warnings

warnings.filterwarnings('ignore')


def svd_nmf_initialization(Z, target_rank=None, energy_threshold=0.90):
    """
    SVD-NMF initialization for Non-negative Matrix Factorization

    Parameters:
    Z: Input matrix (m x n)
    target_rank: Target rank p, if None then automatically selected based on energy threshold
    energy_threshold: Energy threshold, default 0.90 (90%)

    Returns:
    W0: Initialized W matrix (m x p)
    H0: Initialized H matrix (p x n)
    p: Selected rank
    """
    Z = np.maximum(Z, 0)
    m, n = Z.shape

    U, s, Vt = la.svd(Z, full_matrices=False)
    sum_all_sv = np.sum(s)

    if target_rank is None:
        cumulative_sum = 0
        p = 0
        for i, sv in enumerate(s):
            cumulative_sum += sv
            if cumulative_sum / sum_all_sv >= energy_threshold:
                p = i + 1
                break
        while (m + n) * p >= m * n and p > 1:
            p -= 1
    else:
        p = min(target_rank, len(s))

    U_p = U[:, :p]
    s_p = s[:p]
    Vt_p = Vt[:p, :]

    W0 = np.abs(U_p)
    Sigma_Vt = np.diag(s_p) @ Vt_p
    H0 = np.abs(Sigma_Vt)

    return W0, H0, p


# Load training data
train_data_path = r'input training csv dir'
train_df = pd.read_csv(train_data_path)
train_data = train_df.values

# Wavelength definition
n_wavelengths = train_data.shape[1]
WVL = np.arange(400, 400 + n_wavelengths * 10, 10)

# NMF spectral vector extraction with SVD initialization
n_components = 4
train_data_nonneg = np.maximum(train_data, 0)

# SVD-NMF initialization
W0, H0, p = svd_nmf_initialization(train_data_nonneg, target_rank=n_components, energy_threshold=0.90)

# Run NMF with SVD initialization
nmf_model = NMF(n_components=n_components,
                init='custom',
                random_state=42,
                max_iter=2000,
                tol=1e-4,
                alpha_W=0.0,
                alpha_H='same',
                l1_ratio=0.0)

W_train = nmf_model.fit_transform(train_data_nonneg, W=W0, H=H0)
H = nmf_model.components_

# Normalize spectral vectors
if H.max() > 1.0 or H.min() < 0:
    scale_factor = H.max()
    H = H / scale_factor
    W_train = W_train * scale_factor

# Sort spectral vectors by usage frequency (high to low)
usage_frequency = np.sum(W_train > 0.01, axis=0) / W_train.shape[0]
importance_order = np.argsort(usage_frequency)[::-1]
H_sorted = H[importance_order, :]

# Save spectral vectors to CSV
output_file = r'output spectral vector csv dir'
os.makedirs(output_file, exist_ok=True)
feature_df = pd.DataFrame()
os.makedirs(os.path.dirname(output_file), exist_ok=True)

feature_df = pd.DataFrame(H_sorted,
                          columns=WVL,
                          index=[f'Spectral Vector_{i + 1}' for i in range(n_components)])
feature_df.index.name = 'Spectral Vector'
feature_df.to_csv(output_file, float_format='%.10f')
