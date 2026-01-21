# Handwritten Digit Recognition using PCA and Machine Learning

## 📌 Project Overview
This project implements a handwritten digit recognition system using classical machine learning techniques. 
The dataset used is the Digit Recognition (MNIST) dataset consisting of grayscale images of digits from 0 to 9.

The complete workflow includes preprocessing, dimensionality reduction, model comparison, model selection, 
and deployment using Streamlit.

---

## 🧠 Why PCA?
Each image contains 784 pixel features, many of which are sparse or redundant.
Principal Component Analysis (PCA) is applied to:
- Reduce dimensionality
- Remove noise
- Improve training efficiency
- Retain 95% of the important variance

---

## 🤖 Algorithms Used
The following machine learning algorithms were trained and evaluated after PCA:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest
- Support Vector Machine (SVM)

### ✅ Best Model
**Support Vector Machine (RBF Kernel)** achieved the highest accuracy and was selected as the final model.

---

## ⚙️ Tech Stack
- Python
- NumPy, Pandas
- scikit-learn
- Joblib
- Streamlit
- Pillow (Image Processing)

---

## 🚀 Deployment
The trained pipeline (Scaler + PCA + Model) is saved using Joblib and loaded into a Streamlit web application.
Users can upload PNG/JPG images of handwritten digits and receive predictions instantly.


