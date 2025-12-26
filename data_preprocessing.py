import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(filepath):
    df = pd.read_csv(filepath)

    # Handle missing values
    df.fillna(df.median(numeric_only=True), inplace=True)
    df.fillna(method='ffill', inplace=True)

    # Convert categorical to numeric
    le = LabelEncoder()
    for col in df.select_dtypes(include='object'):
        df[col] = le.fit_transform(df[col])

    return df
