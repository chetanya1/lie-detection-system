import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

WINDOW_SIZE = 1400

# --------------------
# Load and prepare data
# --------------------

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

# Convert labels first
y = y - 1
y = to_categorical(y, num_classes=4)

# Split first
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit scaler ONLY on training data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
import joblib
joblib.dump(scaler, "models/scaler.pkl")
# Reshape for CNN
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# --------------------
# Build CNN
# --------------------

model = Sequential([
    Conv1D(32, kernel_size=5, activation='relu', input_shape=(1400, 1)),
    MaxPooling1D(pool_size=2),

    Conv1D(64, kernel_size=5, activation='relu'),
    MaxPooling1D(pool_size=2),

    Conv1D(128, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --------------------
# Train
# --------------------

history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# --------------------
# Evaluate
# --------------------

loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Convert one-hot back to labels
y_test_labels = np.argmax(y_test, axis=1)
y_pred = model.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_labels, y_pred_labels))

print("\nClassification Report:")
print(classification_report(y_test_labels, y_pred_labels))

# Save model
model.save("models/ecg_cnn_model.h5")
joblib.dump(scaler, "models/scaler.pkl")