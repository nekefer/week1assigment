# NBA Player Data Analysis and Feature Engineering

## Project Overview

This project analyzes NBA player statistics from 1996 to 2022 using Python for data cleaning, visualization, feature engineering, and machine learning preparation.

The objective of the project is to explore player demographics and performance trends while preparing the dataset for future predictive modeling tasks.

---

## Dataset

Dataset used: **NBA Players Dataset**

The dataset contains:

- 12,844 rows
- 22 columns
- NBA player statistics from 1996–2022

### Important Features

- `player_name`
- `age`
- `player_height`
- `height_ft`
- `player_weight`
- `country`
- `pts`
- `reb`
- `ast`
- `net_rating`
- `season`

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

## Data Cleaning

The following preprocessing steps were performed:

- Removed unnecessary column:
  - `Unnamed: 0`
- Handled missing values in:
  - `college`
- Verified dataset consistency
- Checked data types and summary statistics

---

## Data Visualization

Several visualizations were created to better understand the dataset.

### Visualizations Included

- Distribution of player ages
- Distribution of player heights in feet
- Boxplot of player weight
- Top 10 player countries
- Correlation heatmap
- Player experience levels
- BMI distribution

---

## Feature Engineering

New features were created to improve analysis and prepare for machine learning.

### Features Created

### Height in Feet

Calculated using:

```python
height_ft = player_height / 30.48
```

### BMI

Calculated using:

```python
BMI = player_weight / ((player_height / 100) ** 2)
```
