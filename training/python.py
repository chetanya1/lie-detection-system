import pickle
import numpy as np

with open("S2.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

print("Main keys:", data.keys())

print("\nSignal keys:", data['signal'].keys())

print("\nChest keys:", data['signal']['chest'].keys())

print("\nECG shape:", data['signal']['chest']['ECG'].shape)

print("\nLabel shape:", data['label'].shape)

print("\nUnique labels:", np.unique(data['label']))