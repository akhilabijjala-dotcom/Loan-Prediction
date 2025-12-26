import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/loan_data.csv")

le = LabelEncoder()
df["Employment_Status"] = le.fit_transform(df["Employment_Status"])

X = df.drop("Loan_Approved", axis=1)
y = df["Loan_Approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)
joblib.dump(model, "loan_model.pkl")

print("✅ Model trained and saved as loan_model.pkl")

