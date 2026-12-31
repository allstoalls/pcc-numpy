"""Compile this file with PCC or run it directly with Python."""

import pcc_numpy as np

a = np.arange(6).reshape(2, 3)
last_column = a[:, -1]
last_column[0] = 10
print(a.tolist())
print((a + np.atleast_2d([1, 2, 3])).tolist())
b = np.fliplr(a)
print((b @ b.T).tolist())
columns = np.hsplit(a, 3)
print(np.rot90(np.hstack(columns)).tolist())
print(np.einsum_path("ij,jk->ik", a, a.T)[0])
x = np.arange(6, dtype=np.int16).reshape(2, 3)[:, ::-1]
print(np.add(x, 2, dtype=np.float32).tolist())
print(np.sum(x, axis=1, where=x > 1, keepdims=True).tolist())
print(np.multiply.accumulate(x, axis=1).tolist())
