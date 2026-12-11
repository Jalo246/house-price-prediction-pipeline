
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# 1. Load the dataset
df = pd.read_excel("data/real_estate.xlsx")

print("Original dataset shape:", df.shape)

# 2. Remove the ID column
df = df.drop(columns=["No"])

# 3. Separate input features and target
X = df.drop(columns=["Y house price of unit area"])

y = df["Y house price of unit area"]

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Create a folder for processed data
os.makedirs("data/processed", exist_ok=True)

# 6. Save training and testing datasets
train_data = X_train.copy()
train_data["Y house price of unit area"] = y_train

test_data = X_test.copy()
test_data["Y house price of unit area"] = y_test

train_data.to_csv("data/processed/train.csv", index=False)
test_data.to_csv("data/processed/test.csv", index=False)

# 7. Display results
print("\nDATA PREPARATION COMPLETED")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining dataset saved successfully.")
print("Testing dataset saved successfully.")
