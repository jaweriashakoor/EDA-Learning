# 📊 Exploratory Data Analysis: From Raw Data to Insights

[![Python](https://img.shields.io/badge/Python-3.14+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Library-Pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Numpy](https://img.shields.io/badge/Library-Numpy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Machine-Learning](https://img.shields.io/badge/Model-Linear%20Regression-FF6F00?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

A structured repository documenting my journey through **Exploratory Data Analysis (EDA)**. This project tracks the transition from basic data manipulation to advanced feature engineering and predictive modeling.

## 📂 Repository Structure

The project is organized into two core phases:

### 🛠️ Phase 1: Basic EDA (`Basic EDA/`)
* **Focus:** Fundamental data discovery and cleaning.
* **Tasks:** * Initial data inspection and handling missing values.
    * Descriptive statistics (Mean, Median, Mode).
    * Basic filtering and sorting using Pandas.
* **Dataset:** `train.csv`

### 🚀 Phase 2: Advance EDA & Modeling (`Advance EDA/`)
* **Focus:** Feature engineering and the bridge to Machine Learning.
* **Tasks:** * **`eda.py`**: Deep-dive analysis, correlation matrices, and identifying data patterns.
    * **`linear.py`**: Implementation of **Linear Regression** to predict outcomes based on analyzed features.
    * **Identity & Transaction Analysis:** Handling complex, multi-table datasets (`train_identity` and `train_transaction`).


## 💡 Technical Skills Demonstrated

* **Data Wrangling:** Merging large datasets and handling high-cardinality categorical features.
* **Outlier Detection:** Identifying anomalies that could skew model performance.
* **Feature Engineering:** Creating new variables to improve the predictive power of the Linear Regression model.
* **Supervised Learning:** Splitting data into training/testing sets to validate model accuracy.


## 🛠️ Setup & Installation

1. **Clone the Repo:**
   ```bash
   git clone [https://github.com/jaweriashakoor/EDA-Learning.git](https://github.com/jaweriashakoor/EDA-Learning.git)
Dataset Note: > ⚠️ Note: Large CSV files (e.g., train_transaction.csv) are ignored by Git to keep the repository lightweight. Please ensure you have the datasets locally in your Advance EDA/ and Basic EDA/ folders to run the scripts.

Install Requirements:

Bash
pip install pandas numpy scikit-learn matplotlib seaborn
📈 Future Goals
[ ] Implement K-Nearest Neighbors (KNN) for classification tasks.

[ ] Add Support Vector Machines (SVM) for complex boundary detection.

[ ] Include data visualization dashboards using Seaborn and Matplotlib.
