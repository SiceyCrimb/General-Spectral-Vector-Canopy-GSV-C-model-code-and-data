import numpy as np
import numpy.linalg as la
import os
import pandas as pd

# Wavelength range
wvl = np.arange(400, 2401, 10)

# Load training data - supports CSV format
R_train = np.genfromtxt(r'D:\Programs\GSV-C\example\GSV-C\global_EMIT_PRISMA_20250422\BR\EMIT_PRISMA_20250422.csv',
                        delimiter=',',
                        skip_header=1,
                        encoding='utf-8')

m, l = R_train.shape

# Select band indices
selected_bands = [15, 45, 125, 175]  # Band indices

# Extract features using Band Ratio method
C_train = R_train[:, selected_bands].T
V = np.dot(la.pinv(C_train.T), R_train)

# Normalize feature vectors
for i in range(V.shape[0]):
    V[i] /= np.abs(V[i]).max()

# Save results
output_file = r'D:\Programs\GSV-C\example\GSV-C\global_EMIT_PRISMA_20250422\output_BR.csv'
os.makedirs(os.path.dirname(output_file), exist_ok=True)

np.savetxt(output_file, V, delimiter=',', fmt='%10.5f')

