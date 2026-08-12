import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

use_interpolation = True
df = pd.read_csv('credit_data(1).csv')


def preprocess(df, interp=True):
    df = df.copy()

    # Treat invalid negative DTI as missing
    df.loc[df['dti'] < 0, 'dti'] = np.nan

    X = df.drop(columns=['isDefault'])
    y = df['isDefault']

    if interp:
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
        categorical_features = X.select_dtypes(include=['object']).columns

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', SimpleImputer(strategy='median'), numeric_features),
                ('cat', SimpleImputer(strategy='most_frequent'), categorical_features)
            ]
        )

        X_imputed = preprocessor.fit_transform(X)

        X_imputed = pd.DataFrame(
            X_imputed,
            columns=numeric_features.tolist() + categorical_features.tolist(),
            index=X.index
        )

        X_imputed[numeric_features] = X_imputed[numeric_features].apply(pd.to_numeric)

    else:
        df_dropna = df.dropna()
        X_imputed = df_dropna.drop(columns=['isDefault'])
        y = df_dropna['isDefault']

        # Date feature engineering
    X_imputed['issueDate'] = pd.to_datetime(X_imputed['issueDate'])

    X_imputed['earliesCreditLine'] = pd.to_datetime(
        X_imputed['earliesCreditLine'],
        format='%b-%Y'
    )

    X_imputed['creditHistoryYears'] = (
                                              X_imputed['issueDate'] - X_imputed['earliesCreditLine']
                                      ).dt.days / 365.25

    X_imputed['issueYear'] = X_imputed['issueDate'].dt.year
    X_imputed['issueMonth'] = X_imputed['issueDate'].dt.month

    X_imputed = X_imputed.drop(columns=['issueDate', 'earliesCreditLine'])

    # Convert employment length to numeric years
    X_imputed['employmentLength'] = (
        X_imputed['employmentLength']
        .replace({
            '< 1 year': '0.5',
            '10+ years': '10'
        })
        .str.extract(r'(\d+\.?\d*)')[0]
        .astype(float)
    )

    # Log-transform skewed variables
    X_imputed['annualIncome'] = np.log1p(X_imputed['annualIncome'])
    X_imputed['revolBal'] = np.log1p(X_imputed['revolBal'])

    # Remove non-informative columns
    X_imputed = X_imputed.drop(columns=['policyCode'], errors='ignore')

    return X_imputed, y


X_imputed, y = preprocess(df, interp=use_interpolation)

df_processed = X_imputed.copy()
df_processed['isDefault'] = y

df_processed.to_csv('credit_data_processed.csv', index=False)