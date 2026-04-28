import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

WINDOW_SIZE = 1400

with open("S2.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

ecg = data['signal']['chest']['ECG'].flatten()
labels = data['label']

X = []
y = []

for i in range(0, len(ecg) - WINDOW_SIZE, WINDOW_SIZE):
    window = ecg[i:i+WINDOW_SIZE]
    window_labels = labels[i:i+WINDOW_SIZE]

    valid_mask = (window_labels == 1) | (window_labels == 2) | (window_labels == 3) | (window_labels == 4)

    if np.sum(valid_mask) < WINDOW_SIZE:
        continue

    majority_label = np.bincount(window_labels).argmax()

    X.append(window)
    y.append(majority_label)

X = np.array(X)
y = np.array(y)

print("Before reshape:", X.shape)

# Normalize
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape for CNN
X = X.reshape(X.shape[0], X.shape[1], 1)

print("After reshape:", X.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)