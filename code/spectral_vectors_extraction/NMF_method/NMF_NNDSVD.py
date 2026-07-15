import numpy as np
import pandas as pd
import os
from sklearn.decomposition import NMF
import warnings

warnings.filterwarnings('ignore')

# Load training data
train_data_path = r'input training csv dir'
train_df = pd.read_csv(train_data_path)
train_data = train_df.values

# Wavelength definition
n_wavelengths = train_data.shape[1]
WVL = np.arange(400, 400 + n_wavelengths * 10, 10)

# NMF feature extraction with nndsvd initialization
n_components = 4
train_data_nonneg = np.maximum(train_data, 0)

# Run NMF with nndsvd initialization
nmf_model = NMF(n_components=n_components,
                init='nndsvd',
                random_state=42,
                max_iter=2000,
                tol=1e-4,
                alpha_W=0.0,
                alpha_H='same',
                l1_ratio=0.0)

W_train = nmf_model.fit_transform(train_data_nonneg)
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
os.makedirs(os.path.dirname(output_file), exist_ok=True)

feature_df = pd.DataFrame(H_sorted,
                          columns=WVL,
                          index=[f'Spectral Vector_{i+1}' for i in range(n_components)])
feature_df.index.name = 'Spectral Vector'
feature_df.to_csv(output_file, float_format='%.10f')

