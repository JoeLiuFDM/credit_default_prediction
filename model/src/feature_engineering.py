import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import KBinsDiscretizer, LabelEncoder, MaxAbsScaler, MinMaxScaler, Normalizer, OneHotEncoder, \
    RobustScaler, \
    StandardScaler


categorical_cols = ["term", "grade", "subGrade", "verificationStatus", "initialListStatus", "applicationType",
                    "homeOwnership", "issueMonth", "purpose"]
numerical_cols = ["loanAmnt", "interestRate", "installment", "employmentTitle", "annualIncome", "postCode",
                  "regionCode", "dti", "ficoRangeLow", "ficoRangeHigh", "openAcc", "pubRec",
                  "pubRecBankruptcies", "revolBal", "revolUtil", "totalAcc", "title", "n0", "n1", "n2", "n3",
                  "n4", "n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12", "n13", "n14", "employmentLength",
                  "creditHistoryYears", "issueYear", "delinquency_2years"]

# numerical_cols = ["loanAmnt", "interestRate", "installment", "employmentTitle", "annualIncome", "postCode", "regionCode", "dti", "ficoRangeLow", "ficoRangeHigh", "openAcc", "pubRec", "pubRecBankruptcies", "revolBal", "revolUtil", "totalAcc", "title", "n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12", "n13", "n14", "employmentLength", "creditHistoryYears", "issueYear", "delinquency_2years", "ficoMean", "installmentIncomeRatio", "loanIncomeRatio"]


def create_features(
    df,
    add_loan_income_ratio=False,
    add_installment_income_ratio=False,
    add_fico_mean=False,
):

    df = df.copy()

    if add_loan_income_ratio:
        df["loanIncomeRatio"] = (
            df["loanAmnt"] / (df["annualIncome"] + 1)
        )

    if add_installment_income_ratio:
        df["installmentIncomeRatio"] = (
            df["installment"] * 12 / (df["annualIncome"] + 1)
        )

    if add_fico_mean:
        df["ficoMean"] = (
            df["ficoRangeLow"] + df["ficoRangeHigh"]
        ) / 2

    return df


def get_scaler(scale):
    if scale == "minmax":
        return MinMaxScaler()
    elif scale == "maxabs":
        return MaxAbsScaler()
    elif scale == "kbins":
        return KBinsDiscretizer()
    elif scale == "norm":
        return Normalizer()
    elif scale == "robust":
        return RobustScaler()
    elif scale == "onehot":
        return OneHotEncoder(drop="if_binary", handle_unknown='ignore', sparse_output=False)
    else:
        return StandardScaler()


def build_preprocessor(
        numerical_cols=None,
        categorical_cols=None,
        num_scaler="standard",
        cat_scaler="onehot",
        scale_num=True,
        scale_cat=True,
):
    transformers = []

    if scale_num:
        transformers.append(
            ("num", get_scaler(num_scaler), numerical_cols)
        )
    else:
        transformers.append(
            ("num", "passthrough", numerical_cols)
        )

    if scale_cat:
        transformers.append(
            ("cat", get_scaler(cat_scaler), categorical_cols)
        )
    else:
        transformers.append(
            ("cat", "passthrough", categorical_cols)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"  # or "passthrough"
    )

    return preprocessor

'''
example usage:

from feature_engineering import *

X = create_features(
    X,
    add_loan_income_ratio=True,
    add_installment_income_ratio=True,
    add_fico_mean=True)
    
preprocessor = build_preprocessor(
    numerical_cols=numerical_cols,
    categorical_cols=categorical_cols,
    num_scaler="minmax",
    cat_scaler="onehot",
    scale_num=False,
    scale_cat=True
)

preprocessor.fit(X)

X_transformed = preprocessor.transform(X)
'''