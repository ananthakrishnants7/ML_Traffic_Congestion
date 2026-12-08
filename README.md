# TrafficSense – Traffic Congestion and Traffic Volume Prediction

## Project Overview

TrafficSense is a Machine Learning-based project designed to analyze and predict traffic volume using historical traffic data and environmental factors.

The project explores how factors such as weather conditions, temperature, holidays, and time-based patterns influence traffic volume. It uses different Machine Learning algorithms to predict the number of vehicles per hour and aims to classify traffic conditions into different congestion severity levels.

## Project Objectives

- Analyze historical traffic patterns and identify peak traffic hours.
- Understand the impact of weather conditions on traffic volume.
- Study traffic variations across weekdays, weekends, and holidays.
- Predict hourly traffic volume using Machine Learning regression algorithms.
- Develop a traffic congestion severity classification system.
- Compare different Machine Learning models based on their performance.

## Dataset

**Dataset:** Metro Interstate Traffic Volume

**Source:** UCI Machine Learning Repository

**Dataset Link:** https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume

**Dataset Information:**
- Total Records: 48,204
- Location: Interstate 94, Minneapolis, Minnesota, USA
- Data Frequency: Hourly observations
- Target Variable: `traffic_volume`

### Features

| Feature | Description |
|---|---|
| holiday | Holiday information |
| temp | Temperature in Kelvin |
| rain_1h | Rainfall in the previous hour |
| snow_1h | Snowfall in the previous hour |
| clouds_all | Cloud coverage percentage |
| weather_main | Main weather condition |
| weather_description | Detailed weather condition |
| date_time | Date and time of observation |
| traffic_volume | Number of vehicles recorded per hour |

## Technologies Used

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web Application:** Streamlit
- **Model Persistence:** Joblib

## Project Workflow

1. **Data Collection:** Obtaining historical traffic data from the UCI repository.
2. **Exploratory Data Analysis:** Analyzing traffic patterns, distributions, correlations, and weather-related trends.
3. **Data Preprocessing:** Handling missing values, investigating duplicate timestamps, and preparing categorical and numerical features.
4. **Feature Engineering:** Extracting Month, Day, Day of Week, and Hour from the timestamp.
5. **Feature Encoding:** Applying One-Hot Encoding to categorical variables.
6. **Model Development:** Training and comparing multiple Machine Learning algorithms.
7. **Model Evaluation:** Evaluating model performance using regression metrics.

## Machine Learning Algorithms

The following regression algorithms have been explored:

- Linear Regression
- K-Nearest Neighbors (KNN) Regressor
- Decision Tree Regressor
- Random Forest Regressor

### Model Evaluation Metrics

- Mean Absolute Error (MAE)
- R² Score
- Root Mean Squared Error (RMSE)

## 📈 Initial Model Performance

The following results were obtained during chronological train-test evaluation:

| Model | R² Score | MAE |
|---|---:|---:|
| Linear Regression | 0.1627 | 1573.89 |
| KNN | 0.7631 | 673.26 |
| Decision Tree | 0.8971 | 354.56 |
| Random Forest | 0.9393 | 273.03 |

**Best Performing Model:** Random Forest Regressor

These are initial experimental results and may change with further preprocessing, validation, and model optimization.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd TrafficSense
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app_v3.py
```

## Project Structure

```text
TrafficSense/
│
├── Metro_Interstate_Traffic_Volume.csv
│
├── Traffic_congestion_prediction.ipynb
│
├── app_v3.py
│
├── Models/
│   └── traffic_model_v2.pkl
│
├── requirements.txt
│
└── README.md
```

*Adjust the folder and model filenames above to match your actual GitHub repository structure.*

## Future Enhancements

- Implement congestion severity classification (Low, Moderate, High).
- Perform hyperparameter tuning to improve model performance.
- Investigate additional feature engineering techniques.
- Improve prediction performance using time-based features.
- Enhance the Streamlit interface with interactive traffic analytics and visualizations.


