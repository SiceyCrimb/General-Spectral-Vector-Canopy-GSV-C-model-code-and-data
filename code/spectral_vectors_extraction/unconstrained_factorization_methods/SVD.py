import numpy as np
import numpy.linalg as la

# Wavelength range
wvl = np.arange(400, 2401, 10)

# Load data - supports CSV format

R = np.genfromtxt('input training csv dir',
                  delimiter=',',
                  skip_header=1,
                  encoding='utf-8')  # Specify UTF-8 encoding


# Perform SVD decomposition
m, l = R.shape
U, S, W = la.svd(R, full_matrices=False)

# Take the first 12 vectors
n = 4
V = W[:n]
V[0] = -V[0]
V[2] = -V[2]

# Normalize
for i in range(n):
    V[i] /= np.abs(V[i]).max()

# Save SVD results
C = np.dot(R, la.pinv(V))
X = np.dot(C, V)
np.savetxt('output SV csv dir', V, delimiter=',', fmt='%10.5f')  # Save as CSV format