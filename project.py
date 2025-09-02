import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
heart_data = pd.read_csv("heart.csv")

X = heart_data.drop(columns='target', axis=1)
y = heart_data['target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy on training data
X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, y_train)
print("Accuracy on Training Data:", training_data_accuracy)

# Accuracy on test data
y_test_prediction = model.predict(X_test)
testing_data_accuracy = accuracy_score(y_test_prediction, y_test)
print("Accuracy on Test Data:", testing_data_accuracy)

# Predict on new data
input_data = (67,1,0,120,237,0,1,71,0,1,1,0,2)
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

prediction = model.predict(input_data_reshaped)
print(prediction)
if(prediction[0]==0):
    print("THe Patient does not having Heart Disease")
else:
    print("THe Patient having Heart Disease")