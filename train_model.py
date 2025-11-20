import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

# 1. Load dataset
df = pd.read_csv("data/student_stress.csv")

# 2. Rename columns to simple names
df = df.rename(columns={
    "Kindly Rate your Sleep Quality 😴": "sleep_quality",
    "How many times a week do you suffer headaches 🤕?": "headache_frequency",
    "How would you rate you academic performance 👩‍🎓?": "academic_performance",
    "how would you rate your study load?": "study_load",
    "How many times a week you practice extracurricular activities 🎾?": "extracurricular_frequency",
    "How would you rate your stress levels?": "stress_level"
})

# 3. Features (inputs) and target (output)
X = df[[
    "sleep_quality",
    "headache_frequency",
    "academic_performance",
    "study_load",
    "extracurricular_frequency"
]]
y = df["stress_level"]

# 4. Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create and train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Check simple accuracy
score = model.score(X_test, y_test)
print(f"R² score on test set: {score:.2f}")

# 7. Save model to file
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to model.pkl")
