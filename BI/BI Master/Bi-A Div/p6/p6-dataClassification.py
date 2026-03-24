# Practical 6: Data Classification using Decision Tree
# Aim: To implement classification using Decision Tree algorithm

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load Iris dataset
iris = load_iris()

X = iris.data        # Features
y = iris.target      # Target labels

# Step 2: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 3: Create Decision Tree model
model = DecisionTreeClassifier()

# Step 4: Train the model
model.fit(X_train, y_train)

# Step 5: Predict the test data
y_pred = model.predict(X_test)

# Step 6: Evaluate the model
print("Accuracy of the model:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
