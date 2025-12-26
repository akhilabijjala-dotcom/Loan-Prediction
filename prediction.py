import numpy as np
import pandas as pd
import joblib

model = joblib.load("loan_model.pkl")


input_data = pd.DataFrame([[
   40,        
    90000,    
    720,       
    100000,    
    60,        
    1 
]], columns=[
    'Age',
    'Income',
    'Credit_Score',
    'Loan_Amount',
    'Loan_Term',
    'Employment_Status'
])


prediction = model.predict(input_data)


if prediction[0] == 1:
    print("✅ Loan Approved")
else:
    print("❌ Loan Rejected")
