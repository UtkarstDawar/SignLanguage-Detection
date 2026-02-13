# 🖐️ Real-Time Sign Language Recognition System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-macOS-orange)
![Platform](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1%2FM2)-gray)
![Status](https://img.shields.io/badge/Status-Active-success)

A high-performance AI system optimized for Apple Silicon (M1/M2) that translates sign language gestures into text in real-time. Built with an LSTM neural network over MediaPipe landmarks and accelerated by `tensorflow-metal`. Includes a modern GUI (CustomTkinter) and a time-based access constraint (18:00–22:00).

---

## Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#️-installation)
- [Quickstart](#-quickstart)
- [Model Architecture](#-model-architecture)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)
- [Author](#-author)

---

## 📖 Overview

This project implements a Sign Language Detection System using Long Short-Term Memory (LSTM) neural networks. Unlike static image classifiers, it analyzes sequences of frames to understand dynamic gestures (motion). It is designed for macOS Apple Silicon devices and uses `tensorflow-metal` for GPU-accelerated training and inference. The GUI is built with `CustomTkinter`, and a simulated security policy restricts usage to 18:00–22:00.

---

## 🚀 Key Features

- ⚡ Apple Silicon Optimization: Leverages `tensorflow-macos` + `tensorflow-metal` for fast training and inference.
- 🎥 Real-Time Sequence Analysis: Uses a 30-frame buffer to detect motion-based signs.
- 🔐 Time-Based Security: Application is “locked” outside 18:00–22:00 to simulate secure terminal usage.
- 🎨 Modern Dark UI: Built with CustomTkinter for a professional interface.
- 📊 Confidence Meter: Dynamic visual feedback for prediction certainty.
- 🦴 Skeleton Toggle: Show/Hide MediaPipe landmarks to optimize performance.

---

## 🛠️ Tech Stack

- Core: Python 3.10+
- Computer Vision: OpenCV, MediaPipe (Holistic)
- Deep Learning: TensorFlow (macOS), Keras, LSTM
- Interface: CustomTkinter, Pillow
- Data Processing: NumPy, Scikit-Learn
- Logging: TensorBoard

---

## 📂 Project Structure

```text
SignLanguage-Detection/
├── MP_Data/                # (Generated) Raw numpy coordinate data for training
├── Logs/                   # (Generated) TensorBoard training logs
├── action.h5               # The trained LSTM model
├── data_collection_m2.py   # Script 1: Capture gestures via webcam
├── train_model.py          # Script 2: Train the neural network
├── main_app_pro.py         # Script 3: The main GUI application
├── requirements.txt        # Project dependencies
└── README.md               # Documentation
```

---

## ⚙️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/UtkarstDawar/SignLanguage-Detection.git
   cd SignLanguage-Detection
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

Notes:
- Ensure Python 3.10 (or 3.11 if your TF version supports it). Apple TensorFlow wheels commonly support 3.10+.
- First run may prompt macOS privacy permissions (Camera). Grant access in System Settings → Privacy & Security → Camera.

---

## ▶️ Quickstart

1. Collect training data (webcam required):
   ```bash
   python data_collection_m2.py
   ```
   - This will create `MP_Data/<action>/<sequence>/keypoints.npy` for each action.
   - Configure your actions list and sequences in the script as needed.

2. Train the model:
   ```bash
   python train_model.py
   ```
   - Outputs `action.h5` and TensorBoard logs under `Logs/`.
   - Optionally view training with TensorBoard:
     ```bash
     tensorboard --logdir Logs
     ```

3. Run the GUI app:
   ```bash
   python main_app_pro.py
   ```
   - Respect the time window (18:00–22:00). Outside this window the app shows a locked state.
   - Toggle skeleton overlays to improve performance if needed.

---

## 🧠 Model Architecture

- Input: Webcam frame (typically 640×480)
- Feature Extraction: MediaPipe Holistic extracts 126 keypoints (x, y, z) across face, hands, and pose
- Sequence: Stack keypoints into sequences of 30 frames
- Classification:
  - LSTM Layer 1: 64 units (return sequences)
  - LSTM Layer 2: 128 units (return sequences)
  - LSTM Layer 3: 64 units
  - Dense Layers: Final probability classification over actions

---

## 🔧 Configuration

- Actions: Define your gesture/action labels in `data_collection_m2.py` and ensure `train_model.py` loads matching labels.
- Sequence Length: Default 30 frames (adjust in both collection and training for consistency).
- Security Window: Implemented in `main_app_pro.py` (18:00–22:00). You may add an environment variable override (e.g., `ALLOW_ANYTIME=1`) if desired.
- Performance:
  - Disable skeleton overlay for maximal FPS.
  - Ensure `tensorflow-metal` is installed and active.

---

## 🧩 Troubleshooting

- Camera access denied:
  - Grant access in System Settings → Privacy & Security → Camera for your terminal/IDE.
- Poor FPS or high CPU usage:
  - Hide landmarks.
  - Close other apps using GPU resources.
  - Verify `tensorflow-metal` is installed and detected.
- TensorFlow not using GPU/metal:
  - Confirm versions in `requirements.txt` are installed in your venv.
  - Ensure you’re on Apple Silicon and using an arm64 Python.
- MediaPipe import errors:
  - Use a compatible Python version (3.10+).
  - Reinstall `mediapipe` in a fresh venv.

---

## 🤝 Contributing

Contributions are welcome! Please fork the repository and open a pull request with your changes. For larger proposals, open an issue first to discuss scope and design.

---

## 📜 License

This project is open-source under the MIT License. See `LICENSE` for details.

---

## 👤 Author

Author: Utkarst Dawar