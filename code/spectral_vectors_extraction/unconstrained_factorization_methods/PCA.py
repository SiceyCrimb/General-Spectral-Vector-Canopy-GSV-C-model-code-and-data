import numpy as np
from sklearn.decomposition import PCA

# Wavelength range
wvl = np.arange(400, 2401, 10)

# Load data - supports CSV format
R = np.genfromtxt(r'D:\Programs\GSV-C\example\GSV-C\global_EMIT_PRISMA_20250422\EMIT_PRISMA_20250422.csv',
                  delimiter=',',
                  skip_header=1,
                  encoding='utf-8')  # Specify UTF-8 encoding

# Data standardization (PCA usually requires centering)
R_centered = R - np.mean(R, axis=0)

# Perform PCA decomposition
n_components = 4  # Extract 12 principal components
pca = PCA(n_components=n_components)
pca.fit(R_centered)

# Get principal components (eigenvectors)
V = pca.components_  # Shape: (n_components, n_features)

# Sign adjustment (optional, keep consistent with SVD code)
V[0] = -V[0]
V[2] = -V[2]

# Normalize
for i in range(n_components):
    V[i] /= np.abs(V[i]).max()

# Save principal components
np.savetxt(r'D:\Programs\GSV-C\example\GSV-C\global_EMIT_PRISMA_20250422\output_PCA.csv',
           V, delimiter=',', fmt='%10.5f')  # Save as CSV format
