import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("datasets/flood_data.csv")

# Create Risk_Level from Rainfall
def create_risk(row):
    if row["Rainfall"] >= 150:
        return "High"
    elif row["Rainfall"] >= 80:
        return "Medium"
    else:
        return "Low"

df["Risk_Level"] = df.apply(create_risk, axis=1)
# Example: create synthetic variation for testing


features = ["Rainfall", "Population", "latitude", "longitude"]
target = "Risk_Level"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Low Risk', 'High Risk'],
    yticklabels=['Low Risk', 'High Risk']
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

plt.show()
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "models/flood_model.pkl")

print("Model saved successfully!")
print(cm)

print(df["Risk_Level"].value_counts())
X = df[["Rainfall","Population","latitude","longitude"]]
y = df["Risk_Level"]

print(y.unique())