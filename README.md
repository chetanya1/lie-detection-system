# 🧠 Lie Detection System using ECG Signals

An AI-powered lie detection system that analyzes ECG (Electrocardiogram) signals to classify human emotional states such as stress, baseline, amusement, and meditation using a Convolutional Neural Network (CNN).

---

## 📌 Overview

This project integrates **machine learning, signal processing, and hardware (Arduino)** to detect physiological patterns associated with stress and potential deception.

The system processes ECG signals in real-time and predicts emotional states using a trained deep learning model.

---

## 🚀 Key Features

* 📊 ECG signal acquisition and preprocessing
* 🧠 CNN-based emotion classification
* ⚡ Real-time prediction pipeline
* 🔌 Arduino integration for sensor data
* 🌐 Web interface using Flask

---

## 🛠️ Tech Stack

| Category        | Technologies Used  |
| --------------- | ------------------ |
| Programming     | Python             |
| ML / AI         | TensorFlow / Keras |
| Backend         | Flask              |
| Hardware        | Arduino            |
| Frontend        | HTML, CSS          |
| Data Processing | NumPy, Pandas      |

---

## 📂 Project Structure

```bash
.
├── app.py
├── models/
│   └── ecg_cnn_model.h5
├── training/
│   ├── train_cnn.py
│   ├── preparedata.py
│   └── windowing.py
├── templates/
│   └── index.html
├── arduino/
│   └── lie_detection/
│       └── lie_detection.ino
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/chetanya1/lie-detection-system.git
cd lie-detection-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
python app.py
```

Open your browser and go to:

```text
http://127.0.0.1:5000
```

---

## 📊 Model Details

* Model Type: Convolutional Neural Network (CNN)
* Input: ECG signal segments
* Output Classes:

  * Baseline
  * Stress
  * Amusement
  * Meditation

---

## ⚠️ Dataset Notice

Due to large file size, the dataset is not included in this repository.

👉 You can use your own ECG dataset or publicly available datasets.

---

## 🧪 Future Improvements

* Improve model accuracy
* Add real-time visualization dashboard
* Deploy as a cloud-based application
* Integrate wearable ECG sensors

---

## 👨‍💻 Author

**Chetanya Sapra**
GitHub: https://github.com/chetanya1

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and share your feedback!
