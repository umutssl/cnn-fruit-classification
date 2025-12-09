# 🍎 Fruit Classification with CNN 

This project is a **Python-based Convolutional Neural Network (CNN)** application for multi-class fruit image classification using the **Fruits-360 dataset**. The model is built and trained using **TensorFlow / Keras** in a fully script-based (`.py`) workflow — no notebooks required.

The project automatically supports:
- ✅ Local machine training
- ✅ Kaggle environment training
- ✅ Data augmentation
- ✅ Model checkpointing
- ✅ Early stopping
- ✅ Training history logging
- ✅ Accuracy & loss visualization

---

## 🚀 Key Features

- Multi-class image classification with CNN
- Fully Python-based training pipeline (`cnn_fruit.py`)
- Automatic dataset path detection (Local & Kaggle)
- Data augmentation for better generalization
- Early stopping to prevent overfitting
- Best model auto-saving with `ModelCheckpoint`
- Training history saved as JSON
- Automatic accuracy & loss plots
- Production-ready model saving (`.h5`)

---

## 🧠 CNN Model Architecture
Input (100x100x3)
→ Conv2D (32) + ReLU + MaxPooling
→ Conv2D (32) + ReLU + MaxPooling
→ Conv2D (64) + ReLU + MaxPooling
→ Flatten
→ Dense (1024) + ReLU
→ Dropout (0.5)
→ Dense (Number of Classes) + Softmax

📊 Training Visualization

The script automatically generates:

✅ Accuracy vs Epoch graph

✅ Loss vs Epoch graph

These graphs help analyze:

Convergence behavior

Overfitting vs underfitting

Model generalization quality

🛠 Technologies Used

Python 3.x

TensorFlow / Keras

NumPy

Matplotlib

Fruits-360 Dataset

🎯 Real-World Applications

Smart agriculture systems

Automated fruit recognition

Retail automation

Computer vision education

Deep learning & CNN demonstrations