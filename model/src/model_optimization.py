import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import make_scorer, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import StratifiedKFold
from model_training import get_model

try:
    from skopt import BayesSearchCV
    BAYES_AVAILABLE = True
except ImportError:
    BAYES_AVAILABLE = False


param_grids = {
    "logistic": [
        {
            "solver": ["liblinear"],
            "penalty": ["l1", "l2"],
            "C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000],
            "max_iter": [5000, 7000, 10000, 20000],
            "class_weight": [None, "balanced"],
        },
        {
            "solver": ["lbfgs"],
            "penalty": ["l2"],
            "C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000],
            "max_iter": [5000, 7000, 10000, 20000],
            "class_weight": [None, "balanced"],
        },
        {
            "solver": ["saga"],
            "penalty": ["l1", "l2"],
            "C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000],
            "max_iter": [5000, 7000, 10000, 20000],
            "class_weight": [None, "balanced"],
        },
    ],

    "decision_tree": {
        "criterion": ["gini", "entropy"],
        "splitter": ["best", "random"],
        "max_depth": np.arange(5, 15, 2),
        "min_samples_split": np.arange(3, 100, 1),
        "min_samples_leaf": np.arange(3, 11, 2),
        "max_features": [None, "sqrt", "log2"],
        "class_weight": [None, "balanced"],
    },

    "random_forest": {
        "n_estimators": np.arange(100, 701, 25),
        "criterion": ["gini", "entropy"],
        "max_depth": np.arange(3, 8, 1),
        "min_samples_split": np.arange(3, 100, 1),
        "min_samples_leaf": np.arange(3, 11, 2),
        "max_features": [None, "sqrt", "log2"],
        "class_weight": [None, "balanced"],
    },

    "xgboost": {
        "booster": ['gbtree', 'dart'],
        "n_estimators": np.arange(100, 701, 25),
        "learning_rate": [0.05, 0.1, 0.3],
        "max_depth": np.arange(2, 15, 2),
        "subsample": [0.7, 0.8, 0.9, 1],
        "colsample_bytree": [0.7, 1],
        "reg_lambda": [0.001, 0.1],
        "reg_alpha": [0.001, 0.1],
    },
}


def get_search_object(
        model,
        model_name,
        strategy="random",
        cv=None,
        scoring="f1",
        n_iter=10,
        n_jobs=-1,
        random_state=42
):
    params = param_grids[model_name]

    if strategy == "grid":
        return GridSearchCV(
            estimator=model,
            param_grid=params,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs
        )

    elif strategy == "random":
        return RandomizedSearchCV(
            estimator=model,
            param_distributions=params,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state
        )

    elif strategy == "bayes":
        if not BAYES_AVAILABLE:
            raise ImportError("BayesSearchCV is not available. Install scikit-optimize first.")

        return BayesSearchCV(
            estimator=model,
            search_spaces=params,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state
        )

    else:
        raise ValueError(f"Unknown tuning strategy: {strategy}")


def hyperparameter_tuning(
        X_train,
        y_train,
        model_names,
        strategy="random",
        cv=None,
        scoring="f1",
        n_iter=10,
        n_jobs=-1,
        random_state=42,
        use_sample_weight=True
):
    best_params = {}
    best_models = {}
    results = []

    if scoring == "f1":
        scoring_metric = make_scorer(
            f1_score,
            average="weighted",
            zero_division=0
        )
    else:
        scoring_metric = scoring

    for model_name in model_names:
        print(f"Tuning model: {model_name}")

        model = get_model(model_name, random_state=random_state)

        search = get_search_object(
            model=model,
            model_name=model_name,
            strategy=strategy,
            cv=cv,
            scoring=scoring_metric,
            n_iter=n_iter,
            n_jobs=n_jobs,
            random_state=random_state
        )

        if use_sample_weight and model_name not in ["logistic"]:
            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train
            )
            search.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            search.fit(X_train, y_train)

        best_params[model_name] = search.best_params_
        best_models[model_name] = search.best_estimator_

        results.append({
            "model": model_name,
            "best_score": search.best_score_,
            "best_params": search.best_params_
        })

    tuning_results = pd.DataFrame(results).sort_values(
        by="best_score",
        ascending=False
    )

    return best_params, best_models, tuning_results
