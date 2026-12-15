import numpy as np
from pathlib import Path

data_dir = Path(__file__).resolve().parent / "Data" / "MNIST"

train_data = np.loadtxt(data_dir / "train.csv", delimiter=",", dtype=np.uint8)
test_data = np.loadtxt(data_dir / "test.csv", delimiter=",", dtype=np.uint8)

y_train = train_data[:, 0].astype(np.int64)
y_test = test_data[:, 0].astype(np.int64)

# The remaining columns contain flattened pixels.
X_train = train_data[:, 1:].astype(np.float32) / 255
X_test = test_data[:, 1:].astype(np.float32) / 255