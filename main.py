import pandas as pd

df = pd.read_csv("data/loan_data.csv")

print(df.shape)       
print(df.columns)    
print(df.isnull().sum())
print(df['Loan_Approved'].value_counts())
from src.data_preprocessing import preprocess_data
from src.model_training import train_model
from sklearn.metrics import accuracy_score

df = preprocess_data("data/loan_data.csv")
model, X_test, y_test = train_model(df)

predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
