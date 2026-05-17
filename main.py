import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# Load Dataset
df = pd.read_csv("all_seasons.csv")


# Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"])


# Handle missing values
df["college"] = df["college"].fillna("Unknown")


# Dataset overview
print(df.info())

print(df.describe())


# -----------------------------
# Exploratory Data Analysis
# -----------------------------


# Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df["age"], bins=20)

plt.title("Distribution of Player Ages")

plt.show()


# Height distribution in feet
df["height_ft"] = (df["player_height"] / 30.48).round(2)

plt.figure(figsize=(8,5))
sns.histplot(df["height_ft"], bins=20)

plt.title("Distribution of Player Heights (Feet)")
plt.xlabel("Height (feet)")

plt.show()


# Weight boxplot
plt.figure(figsize=(8,5))
sns.boxplot(x=df["player_weight"])

plt.title("Boxplot of Player Weight")

plt.show()


# Country distribution
plt.figure(figsize=(10,5))

df["country"].value_counts().head(10).plot(kind="bar")

plt.title("Top 10 Player Countries")

plt.show()


# Correlation heatmap
plt.figure(figsize=(10,8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()


# -----------------------------
# Outlier Detection
# -----------------------------


Q1 = df["player_weight"].quantile(0.25)

Q3 = df["player_weight"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR


outliers = df[
    (df["player_weight"] < lower_bound) |
    (df["player_weight"] > upper_bound)
]

print(outliers[["player_name", "player_weight"]])


# -----------------------------
# Feature Engineering
# -----------------------------


df["BMI"] = (
    df["player_weight"] /
    ((df["player_height"] / 100) ** 2)
)


def experience_level(age):

    if age <= 24:
        return "Young"

    elif age <= 30:
        return "Prime"

    else:
        return "Veteran"


df["experience_level"] = (
    df["age"].apply(experience_level)
)


df["international_player"] = np.where(
    df["country"] == "USA",
    0,
    1
)


# Experience level graph
plt.figure(figsize=(8,5))

sns.countplot(x=df["experience_level"])

plt.title("Player Experience Levels")

plt.show()


# BMI graph
plt.figure(figsize=(8,5))

sns.histplot(df["BMI"], bins=20)

plt.title("Distribution of Player BMI")

plt.show()


# -----------------------------
# Scaling
# -----------------------------


columns_to_scale = [
    "age",
    "height_ft",
    "player_weight",
    "pts",
    "reb",
    "ast",
    "BMI"
]


scaler = StandardScaler()

df[columns_to_scale] = scaler.fit_transform(
    df[columns_to_scale]
)

print(df[columns_to_scale].head())


# -----------------------------
# Train/Test Split
# -----------------------------


X = df[
    [
        "age",
        "height_ft",
        "player_weight",
        "reb",
        "ast",
        "BMI"
    ]
]

y = df["pts"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print(X_train.shape)

print(X_test.shape)


# -----------------------------
# Conclusion
# -----------------------------

print("NBA player analysis completed successfully.")
