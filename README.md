# Network Traffic Analysis Using Machine Learning

A machine learning project that analyzes network traffic records and classifies them as **BENIGN** or **DDoS** using supervised learning algorithms.

## Project Overview

This project uses the CICIDS2017 dataset to explore network traffic patterns, preprocess traffic records, select relevant features, and train machine learning models to distinguish normal traffic from Distributed Denial of Service (DDoS) traffic.

Two classification algorithms are implemented and evaluated:

- Decision Tree
- Random Forest

A Streamlit dashboard provides an interactive interface for exploring traffic data, reviewing model performance, and testing traffic predictions.

**Note:** This project performs offline classification of dataset records. It does not monitor live network traffic or automatically block attacks.

## Objectives

- Explore and understand network traffic data.
- Clean and preprocess the dataset.
- Analyze differences between BENIGN and DDoS traffic.
- Select important features for classification.
- Train and evaluate machine learning models.
- Build a traffic prediction program.
- Develop an interactive Streamlit dashboard.

## Dataset

**Dataset:** CICIDS2017  
**Selected file:** `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

Dataset source: [Canadian Institute for Cybersecurity – CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)

The selected dataset initially contained:

- 225,745 records
- 78 input features
- 1 target column (`Label`)

After preprocessing:

- 223,110 records
- 78 input features
- 1 target column
- No missing values or duplicate records

### Class Distribution After Cleaning

| Class | Records | Percentage |
|---|---:|---:|
| BENIGN | 95,094 | 42.62% |
| DDoS | 128,016 | 57.38% |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit
- Joblib

## Project Workflow

1. **Data Exploration:** Inspected the dataset structure, columns, and records.
2. **Data Cleaning:** Handled missing values, infinite values, negative values, and duplicate records.
3. **Exploratory Data Analysis:** Compared traffic characteristics and visualized distributions.
4. **Feature Selection:** Selected the 10 most relevant features using correlation analysis.
5. **Data Splitting:** Divided the data into 80% training and 20% testing sets.
6. **Model Training:** Trained Decision Tree and Random Forest classifiers.
7. **Model Evaluation:** Compared accuracy and classification errors.
8. **Prediction:** Developed a program to classify individual traffic records.
9. **Dashboard:** Built an interactive Streamlit application.

## Model Performance

Both models were evaluated using the same test dataset.

| Model | Accuracy | Correct Predictions | Incorrect Predictions |
|---|---:|---:|---:|
| Decision Tree | 99.95% | 44,601 | 21 |
| Random Forest | 99.96% | 44,603 | 19 |

**Selected Model:** Random Forest

The Random Forest model achieved slightly higher accuracy than the Decision Tree model.

### Random Forest Confusion Matrix

| Actual / Predicted | BENIGN | DDoS |
|---|---:|---:|
| BENIGN | 19,016 | 3 |
| DDoS | 16 | 25,587 |

## Project Structure

```text
Network_Traffic_Analysis/
│
├── dataset/
│   └── MachineLearningCVE/
│
├── models/
│   └── random_forest_model.pkl
│
├── results/
│   ├── cleaning_report.txt
│   └── model_comparison.csv
│
├── src/
│   ├── inspect_dataset.py
│   ├── clean_dataset.py
│   ├── analyze_cleaned_data.py
│   ├── feature_analysis.py
│   ├── select_features.py
│   ├── split_dataset.py
│   ├── train_decision_tree.py
│   ├── train_random_forest.py
│   ├── compare_models.py
│   ├── save_model.py
│   ├── predict_traffic.py
│   └── visualize_traffic.py
│
├── visualizations/
│
├── dashboard.py
├── requirements.txt
└── README.md
```

Some generated datasets and intermediate CSV files are excluded from the GitHub repository to keep it lightweight.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/feeharehman20-spec/Network-Traffic-Analysis-ML.git
```

### 2. Navigate to the project folder

```bash
cd Network-Traffic-Analysis-ML
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Prepare the dataset

Download CICIDS2017 and place the selected CSV file in:

```text
dataset/MachineLearningCVE/
```

Run the preprocessing and model-development scripts to generate the intermediate files and trained model. The original dataset and generated intermediate CSV files are not included in this repository.

### 6. Run the Streamlit dashboard

```bash
python -m streamlit run dashboard.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

### 7. Run the prediction program

After preparing the required data and saved model:

```bash
python src/predict_traffic.py
```

Enter the requested traffic feature values to receive a BENIGN or DDoS prediction.

## Limitations

- The project uses an offline, labelled dataset rather than live network traffic.
- Classification is limited to BENIGN and DDoS classes.
- Model performance is based on the selected CICIDS2017 dataset.
- Feature selection and data preprocessing were performed before the train-test split, which may introduce data leakage and make the reported performance optimistic.
- Predictions depend on the selected features and the quality of input data.

## Future Improvements

- Apply preprocessing and feature selection within a training pipeline to prevent data leakage.
- Evaluate the model on independent datasets.
- Extend classification to additional attack categories.
- Explore live network traffic integration.
- Improve the dashboard with additional evaluation metrics.

## Dashboard Screenshots

### Dashboard Overview
![Dashboard Overview](screenshots/dashboard-overview.png)

### Traffic Analysis
![Traffic Analysis](screenshots/traffic-analysis.png)

### Model Performance
![Model Performance](screenshots/model-performance.png)

### Traffic Prediction
![Traffic Prediction](screenshots/traffic-prediction.png)

## Author

**Cybersecurity and Data Science Student**

GitHub: [@feeharehman20-spec](https://github.com/feeharehman20-spec)

---

*This project was developed for academic learning and practical exploration of machine learning techniques in network traffic analysis.*