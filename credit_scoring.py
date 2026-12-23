
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load dataset
data = pd.read_csv("credit_data.csv")

print("CREDIT SCORING MODEL")
print("--------------------")
print("\nDataset:")
print(data.head())

# Separate input and output
X = data.drop("creditworthy", axis=1)
y = data["creditworthy"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Predict a new applicant
new_applicant = pd.DataFrame([{
    "income": 40000,
    "loan_amount": 10000,
    "credit_history": 1,
    "employment_years": 5,
    "debt": 5000
}])

new_scaled = scaler.transform(new_applicant)
prediction = model.predict(new_scaled)

print("\nNew Applicant Prediction:")

if prediction[0] == 1:
    print("Creditworthy")
else:
    print("Not Creditworthy")

# Display confusion matrix
plt.figure(figsize=(6, 4))
plt.imshow(confusion_matrix(y_test, y_pred), cmap="Blues")
plt.title("Credit Scoring Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.savefig("confusion_matrix.png")
plt.show()
