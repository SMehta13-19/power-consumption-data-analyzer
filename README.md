# Power Consumption Data Analyzer

## Overview

Power Consumption Data Analyzer is a Python-based analytics platform designed to monitor, analyze, and forecast electrical power consumption patterns.

The project combines statistical analysis, anomaly detection, machine learning forecasting, energy cost estimation, and data visualization to provide actionable insights into energy usage behavior.

This project demonstrates real-world applications of Data Analytics, Machine Learning, Statistics, and Energy Management using Python.

---

## Features

### Statistical Analysis
- Mean, Median, Standard Deviation
- Quartile & IQR Analysis
- Skewness & Kurtosis Calculation
- Distribution Analysis

### Anomaly Detection
- IQR-Based Outlier Detection
- Z-Score Based Anomaly Detection
- Automatic Flagging of Unusual Consumption Patterns

### Temporal Pattern Analysis
- Hourly Consumption Trends
- Daily Consumption Analysis
- Monthly Consumption Analysis
- Heatmap-Based Pattern Visualization

### Peak Consumption Detection
- Peak Load Identification
- High Usage Period Detection
- Duration Analysis of Peak Events

### Machine Learning Forecasting
- Linear Regression Model
- Future Power Consumption Prediction
- Feature Importance Analysis
- Forecast Accuracy Measurement (R² Score)

### Energy Cost Analysis
- Daily Cost Estimation
- Monthly Cost Estimation
- Total Energy Consumption Calculation
- Cost Optimization Recommendations

### Data Visualization Dashboard
- Consumption Trend Analysis
- Distribution Histograms
- Hourly Usage Patterns
- Daily Usage Patterns
- Consumption Heatmaps

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- SciPy
- Statistics
- Machine Learning

---

## Project Architecture

```text
Power Consumption Data
          │
          ▼
   Data Processing
          │
          ▼
 Statistical Analysis
          │
          ▼
 Anomaly Detection
          │
          ▼
 Pattern Analysis
          │
          ▼
 Forecasting Model
          │
          ▼
 Cost Analysis
          │
          ▼
 Visualization Dashboard
          │
          ▼
   Analytical Report
```

---

## Project Structure

```text
power-consumption-data-analyzer/
│
├── screenshots/
│   ├── dashboard.png
│   ├── forecast.png
│   ├── anomaly_detection.png
│   ├── heatmap.png
│   └── report.png
│
├── sample_data/
│   └── sample_power_data.csv
│
├── power_analyzer.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## Key Functionalities

### Data Loading

Load power consumption data from CSV files.

```python
analyzer = PowerConsumptionAnalyzer()
analyzer.load_csv("power_data.csv")
```

### Generate Sample Dataset

```python
analyzer.generate_sample_data(days=60)
```

### Statistical Analysis

```python
stats = analyzer.basic_statistics()
```

### Detect Anomalies

```python
anomalies = analyzer.detect_anomalies(method='iqr')
```

### Forecast Future Consumption

```python
forecast = analyzer.forecast_consumption(periods=48)
```

### Generate Reports

```python
analyzer.generate_report()
```

### Create Visualizations

```python
analyzer.plot_analysis()
```

---

## Sample Output

### Statistical Analysis

```text
Mean Consumption: 128.45 Watts
Median Consumption: 126.10 Watts
Maximum Consumption: 214.30 Watts
Minimum Consumption: 52.70 Watts
```

### Forecast Results

```text
Forecast R² Score: 0.89
Next 48-Hour Consumption Prediction Generated Successfully
```

### Energy Cost Analysis

```text
Total Energy Consumed: 185.40 kWh
Total Cost: $22.25
Average Daily Cost: $0.74
```

---

## Visualizations

### Power Consumption Dashboard

![Power Consumption Dashboard](screenshots/dashboard.png)

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/power-consumption-data-analyzer.git
```

Navigate to the project directory:

```bash
cd power-consumption-data-analyzer
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Project

```bash
python power_analyzer.py
```

---

## Applications

- Smart Grid Analytics
- Energy Management Systems
- Industrial Energy Monitoring
- IoT-Based Energy Solutions
- Utility Consumption Analysis
- Predictive Maintenance
- Cost Optimization

---

## Future Enhancements

- Deep Learning Forecasting Models (LSTM)
- Real-Time IoT Sensor Integration
- Web Dashboard using Flask
- Cloud Deployment
- REST API Support
- Renewable Energy Analysis
- Interactive Power BI Dashboard

---

## Skills Demonstrated

- Data Analysis
- Data Visualization
- Machine Learning
- Statistical Analysis
- Forecasting
- Time Series Analytics
- Python Programming
- Object-Oriented Programming
- Energy Analytics
- Problem Solving

---

## Resume Description

Developed a Power Consumption Data Analyzer using Python, Pandas, NumPy, and Scikit-Learn to perform statistical analysis, anomaly detection, forecasting, peak load detection, energy cost optimization, and visualization of power consumption patterns.

---

## Author

**Soumya Mehta**

B.Tech Electronics & Communication Engineering

CCNA Certified | Python Developer | Data Analytics Enthusiast

GitHub: https://github.com/SMehta13-19