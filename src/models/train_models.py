import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv("data/equilend_mock_data.csv")

print("Columns in dataset:", df.columns)

# Encode gender
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])

# Features & target
X = df[['gender', 'monthly_income', 'utility_bill_average', 'repayment_history_pct']]
y = df['default_status']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("✅ Model trained successfully")

# Save model
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
model_path = os.path.join(base_dir, "model.pkl")

joblib.dump(model, model_path)

print("✅ Model saved at:", model_path)