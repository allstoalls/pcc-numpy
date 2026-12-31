"""Compile this file with PCC or run it directly with Python."""

import pcc_numpy as np

a = np.arange(6).reshape(2, 3)
last_column = a[:, -1]
last_column[0] = 10
print(a.tolist())
print((a + np.atleast_2d([1, 2, 3])).tolist())
b = np.fliplr(a)
print((b @ b.T).tolist())
