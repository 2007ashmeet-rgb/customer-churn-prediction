# Customer Churn Prediction Engine

An end-to-end machine learning and deep learning pipeline built to identify telecom subscribers at risk of leaving a service. This project tackles real-world data science challenges like severe class imbalance and feature scaling for neural networks.

## 🛠️ Tech Stack & Libraries
* **Language:** Python
* **Data Handling:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn, Imbalanced-Learn (SMOTE)
* **Deep Learning:** TensorFlow & Keras

## 📋 Project Pipeline
1. **Data Cleaning:** Resolved structural missing values and forced correct numeric type casting on behavioral columns.
2. **Feature Engineering:** One-hot encoded categorical text metrics into multi-class binary numeric frameworks.
3. **Imbalance Rectification:** Partitioned data into Train/Test matrices *before* utilizing **SMOTE** to generate synthetic minority data without creating data leakage.
4. **Modeling:** Trained and benchmarked **Logistic Regression**, **Decision Trees**, and a multi-layer **Sequential Neural Network**.

## 📈 Key Performance Insights
* **The Imbalance Trap:** Standard model evaluation on skewed retention data artificially inflates accuracy.
* **The Metric Shift:** Optimized all architectures with a primary focus on **Recall, Precision, and ROC-AUC** metrics over raw accuracy to capture true financial churn risk.

## 🚀 How to Run the Notebook
1. Clone this repository.
2. Install dependencies via Conda:
   ```bash
   conda install pandas numpy matplotlib seaborn scikit-learn tensorflow
   conda install -c conda-forge imbalanced-learn