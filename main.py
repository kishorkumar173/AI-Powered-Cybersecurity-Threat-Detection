import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from src.preprocessing import preprocess_data
from src.model import train_model, save_model
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.metrics
from src.utils import generate_alert

# Load dataset
data = pd.read_csv("data/cyber_data.csv")

print(data['label'].value_counts())
# Preprocess
X, y = preprocess_data(data)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = train_model(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# 🚨 ALERT SYSTEM (ADD HERE)
from src.utils import generate_alert

print("\nSample Alerts:\n")
for i in range(5):
    print(generate_alert(y_pred[i]))

# Results
print("Confusion Matrix:")
print(sklearn.metrics.confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
save_model(model)
# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

plt.figure()
sns.countplot(x=data['label'])
plt.title("Attack vs Normal Distribution")

plt.savefig("outputs/label_distribution.png")
plt.show()

print("\nSample Alerts:\n")
for i in range(5):
    print(generate_alert(y_pred[i]))