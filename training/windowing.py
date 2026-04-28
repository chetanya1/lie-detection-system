import pickle
import numpy as np

WINDOW_SIZE = 1400  # 2 seconds (700 Hz)

with open("S2.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

ecg = data['signal']['chest']['ECG'].flatten()
labels = data['label']

X = []
y = []

for i in range(0, len(ecg) - WINDOW_SIZE, WINDOW_SIZE):
    window = ecg[i:i+WINDOW_SIZE]
    window_labels = labels[i:i+WINDOW_SIZE]

    # Remove unwanted labels
    valid_mask = (window_labels == 1) | (window_labels == 2) | (window_labels == 3) | (window_labels == 4)
    
    if np.sum(valid_mask) < WINDOW_SIZE:
        continue

    # Majority label
    majority_label = np.bincount(window_labels).argmax()

    X.append(window)
    y.append(majority_label)

X = np.array(X)
y = np.array(y)

print("Windowed data shape:", X.shape)
print("Window labels shape:", y.shape)
print("Unique window labels:", np.unique(y))