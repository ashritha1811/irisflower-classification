# =======================
# 1. Import Libraries
# =======================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =======================
# 2. Load Dataset
# =======================
# Make sure Iris.csv is in the same folder
df = pd.read_csv("Iris.csv")

print(df.head())
print("\nDataset shape:", df.shape)

# Drop Id column if present
if 'Id' in df.columns:
    df = df.drop('Id', axis=1)

# =======================
# 3. Data Exploration
# =======================
sns.pairplot(df, hue='species', markers=["o", "s", "D"])
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(df.drop('species', axis=1).corr(), annot=True, cmap='coolwarm')
plt.show()

# =======================
# 4. Encode Target Variable
# =======================
le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])

# Features and target
X = df.drop('species', axis=1)
y = df['species']

# =======================
# 5. Train-Test Split
# =======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =======================
# 6. Train Model
# =======================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# =======================
# 7. Predictions
# =======================
y_pred = model.predict(X_test)

# =======================
# 8. Evaluation
# =======================
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
