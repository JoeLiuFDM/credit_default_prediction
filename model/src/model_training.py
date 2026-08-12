import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
# from model_optimization import hyperparameter_tuning


def get_model(model_name, random_state=42):
    model_name = model_name.lower()

    if model_name == "logistic":
        return LogisticRegression(
            class_weight='balanced'
        )

    elif model_name == "decision_tree":
        return DecisionTreeClassifier(
            class_weight='balanced'
        )

    elif model_name == "random_forest":
        return RandomForestClassifier(
            class_weight='balanced'
        )

    elif model_name == "xgboost":
        return XGBClassifier(eval_metric='logloss', tree_method='hist',
                             objective='binary:logistic', gamma=0)

    else:
        raise ValueError(f"Unknown model name: {model_name}")


def get_sampler(sampling_method=None, random_state=42):
    if sampling_method is None or sampling_method == "none":
        return None

    sampling_method = sampling_method.lower()

    if sampling_method == "smote":
        return SMOTE(random_state=random_state)

    elif sampling_method == "random_over":
        return RandomOverSampler(random_state=random_state)

    elif sampling_method == "random_under":
        return RandomUnderSampler(random_state=random_state)

    else:
        raise ValueError(f"Unknown sampling method: {sampling_method}")


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        results["roc_auc"] = roc_auc_score(y_test, y_prob)

    return results


def split_dataset(
        X,
        y,
        test_ratio=0.1,
        random_state=42,
        stratify=True,
):
    stratify_y = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=stratify_y,
    )

    return X_train, X_test, y_train, y_test


def train_credit_default_model(
    X,
    y,
    preprocessor=None,
    model_names=None,
    test_size=0.1,
    random_state=42,
    stratify=True,
    do_sampling=False,
    sampling_method="smote",
    do_kfold=False,
    n_splits=5,
    do_hp_tuning=False,
    tuning_strategy="random",
    n_iter=10,
    n_jobs=1,
    scoring="f1",
    checkpoint_dir="model_checkpoints",
    save_checkpoints=True,
):
    import os
    import joblib

    if model_names is None:
        model_names = [
            "logistic",
            "decision_tree",
            "random_forest",
            "xgboost",
        ]

    if do_hp_tuning and not do_kfold:
        raise ValueError(
            "Hyperparameter tuning requires cross-validation. "
            "Set do_kfold=True."
        )

    if save_checkpoints:
        os.makedirs(checkpoint_dir, exist_ok=True)

    stratify_y = y if stratify else None

    # Train-test split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_y,
    )
    # Preprocessing
    if preprocessor is not None:
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)

        try:
            feature_names = preprocessor.get_feature_names_out()
            feature_names = [
                name.replace("num__", "").replace("cat__", "")
                for name in feature_names
            ]
        except Exception:
            feature_names = [
                f"feature_{i}"
                for i in range(X_train_transformed.shape[1])
            ]

        # Sparse output must be converted before creating DataFrames
        if hasattr(X_train_transformed, "toarray"):
            X_train_transformed = X_train_transformed.toarray()

        if hasattr(X_test_transformed, "toarray"):
            X_test_transformed = X_test_transformed.toarray()

        X_train = pd.DataFrame(
            X_train_transformed,
            columns=feature_names,
            index=y_train.index,
        )

        X_test = pd.DataFrame(
            X_test_transformed,
            columns=feature_names,
            index=y_test.index,
        )
    # Sampling
    if do_sampling:
        sampler = get_sampler(
            sampling_method,
            random_state=random_state,
        )

        if sampler is None:
            raise ValueError(
                f"Unknown sampling method: {sampling_method}"
            )

        X_train, y_train = sampler.fit_resample(
            X_train,
            y_train,
        )
    # Cross-validation object
    if do_kfold:
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )
    else:
        cv = None

    results = {}
    cv_results_all = {}
    trained_models = {}
    best_params = {}

    scoring_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]
    # Train each model
    for model_name in model_names:
        print(f"\nTraining model: {model_name}")

        try:
            if do_hp_tuning:
                print(
                    "Hyperparameter tuning enabled for: "
                    f"{model_name}"
                )

                tuned_params, tuned_models, tuning_results = (
                    hyperparameter_tuning(
                        X_train=X_train,
                        y_train=y_train,
                        model_names=[model_name],
                        strategy=tuning_strategy,
                        cv=cv,
                        scoring=scoring,
                        n_iter=n_iter,
                        n_jobs=n_jobs,
                        random_state=random_state,
                        use_sample_weight=True,
                    )
                )

                if model_name not in tuned_models:
                    raise KeyError(
                        f"No tuned model returned for {model_name}."
                    )

                model = tuned_models[model_name]

                best_params[model_name] = tuned_params.get(
                    model_name,
                    {},
                )

                # Store only this model's tuning result
                if tuning_results is None:
                    cv_results_all[model_name] = {}

                elif (
                    isinstance(tuning_results, dict)
                    and model_name in tuning_results
                ):
                    model_tuning_result = tuning_results[model_name]

                    if isinstance(model_tuning_result, dict):
                        cv_results_all[model_name] = (
                            model_tuning_result.copy()
                        )
                    else:
                        cv_results_all[model_name] = {
                            "tuning_score": model_tuning_result
                        }

                elif isinstance(tuning_results, dict):
                    # tuning_results may already be the metric dictionary
                    cv_results_all[model_name] = (
                        tuning_results.copy()
                    )

                else:
                    cv_results_all[model_name] = {
                        "tuning_score": tuning_results
                    }
            else:
                model = get_model(
                    model_name,
                    random_state=random_state,
                )

                if do_kfold:
                    model_cv_results = cross_validate(
                        model,
                        X_train,
                        y_train,
                        cv=cv,
                        scoring=scoring_metrics,
                        n_jobs=n_jobs,
                        return_train_score=False,
                    )

                    cv_summary = {}

                    for metric in scoring_metrics:
                        metric_values = model_cv_results[
                            f"test_{metric}"
                        ]

                        cv_summary[f"{metric}_mean"] = float(
                            np.mean(metric_values)
                        )

                        cv_summary[f"{metric}_std"] = float(
                            np.std(metric_values)
                        )

                    cv_results_all[model_name] = cv_summary

                    print("Cross-validation results:")

                    for metric in scoring_metrics:
                        mean_value = cv_summary[
                            f"{metric}_mean"
                        ]
                        std_value = cv_summary[
                            f"{metric}_std"
                        ]

                        print(
                            f"  {metric}: "
                            f"{mean_value:.4f} "
                            f"(+/- {std_value:.4f})"
                        )

                model.fit(X_train, y_train)
                best_params[model_name] = model.get_params()
            # Held-out test evaluation
            model_results = evaluate_model(
                model,
                X_test,
                y_test,
            )

            results[model_name] = model_results
            trained_models[model_name] = model

            print("Held-out test-set results:")

            for metric, value in model_results.items():
                if np.isscalar(value):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")

            if save_checkpoints:
                model_path = os.path.join(
                    checkpoint_dir,
                    f"{model_name}_model.joblib",
                )

                joblib.dump(model, model_path)

                joblib.dump(
                    results,
                    os.path.join(
                        checkpoint_dir,
                        "results.joblib",
                    ),
                )

                joblib.dump(
                    cv_results_all,
                    os.path.join(
                        checkpoint_dir,
                        "cv_results_all.joblib",
                    ),
                )

                joblib.dump(
                    best_params,
                    os.path.join(
                        checkpoint_dir,
                        "best_params.joblib",
                    ),
                )

                print(f"Checkpoint saved: {model_path}")

        except Exception as error:
            # Save all successfully completed work before raising
            if save_checkpoints:
                joblib.dump(
                    trained_models,
                    os.path.join(
                        checkpoint_dir,
                        "trained_models_before_error.joblib",
                    ),
                )

                joblib.dump(
                    results,
                    os.path.join(
                        checkpoint_dir,
                        "results_before_error.joblib",
                    ),
                )

                joblib.dump(
                    cv_results_all,
                    os.path.join(
                        checkpoint_dir,
                        "cv_results_before_error.joblib",
                    ),
                )

                joblib.dump(
                    best_params,
                    os.path.join(
                        checkpoint_dir,
                        "best_params_before_error.joblib",
                    ),
                )

            raise RuntimeError(
                f"Training failed for model '{model_name}'. "
                "Previously completed models were saved."
            ) from error

    # Held-out test-set performance table
    results_df = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    results_df.index.name = "model"

    if (
        not results_df.empty
        and "roc_auc" in results_df.columns
    ):
        results_df = results_df.sort_values(
            by="roc_auc",
            ascending=False,
        )

    cv_rows = []

    for model_name, model_cv_result in cv_results_all.items():
        row = {"model": model_name}

        if isinstance(model_cv_result, dict):
            for key, value in model_cv_result.items():
                # Keep scalar values directly
                if np.isscalar(value) or value is None:
                    row[key] = value
                else:
                    # Prevent arrays/lists from breaking DataFrame creation
                    row[key] = str(value)
        else:
            row["cv_score"] = model_cv_result

        cv_rows.append(row)

    cv_results_df = pd.DataFrame(cv_rows)

    if not cv_results_df.empty:
        cv_results_df = cv_results_df.set_index("model")

    # Best-parameter table
    parameter_rows = []

    for model_name, model_params in best_params.items():
        if isinstance(model_params, dict):
            for param, value in model_params.items():
                parameter_rows.append(
                    {
                        "model": model_name,
                        "parameter": param,
                        "value": value,
                    }
                )
        else:
            parameter_rows.append(
                {
                    "model": model_name,
                    "parameter": "best_params",
                    "value": model_params,
                }
            )

    params_df = pd.DataFrame(parameter_rows)

    # Save final tables

    if save_checkpoints:
        results_df.to_csv(
            os.path.join(
                checkpoint_dir,
                "test_results.csv",
            )
        )

        cv_results_df.to_csv(
            os.path.join(
                checkpoint_dir,
                "cv_results.csv",
            )
        )

        params_df.to_csv(
            os.path.join(
                checkpoint_dir,
                "best_parameters.csv",
            ),
            index=False,
        )

        joblib.dump(
            trained_models,
            os.path.join(
                checkpoint_dir,
                "all_trained_models.joblib",
            ),
        )

    return (
        trained_models,
        results_df,
        cv_results_df,
        params_df,
        X_train,
        X_test,
        y_train,
        y_test,
    )

'''
example usage:
from model_training import (
    get_model,
    get_sampler,
    evaluate_model,
    split_dataset,
    train_credit_default_model,
)

from model_optimisation import (
    param_grids,
    get_search_object,
    hyperparameter_tuning,
)

DO_SAMPLING = False
SAMPLING_METHOD = "smote"

DO_KFOLD = False
N_SPLITS = 5
ALLOW_HP_TUNING = False

MODEL_NAMES = [
    "logistic",
    "decision_tree",
    "random_forest",
    "xgboost"
]

trained_models, results_df, params_df, X_train, X_test, y_train, y_test = train_credit_default_model(
    X=X_imputed,
    y=y,
    preprocessor=preprocessor,
    model_names=MODEL_NAMES,
    test_size=0.2,
    random_state=42,
    stratify=True,
    do_sampling=DO_SAMPLING,
    sampling_method="smote",
    do_kfold=DO_KFOLD,
    n_splits=N_SPLITS,
    do_hp_tuning=ALLOW_HP_TUNING,
    tuning_strategy="random",
    n_iter=10,
    scoring="f1"
)
'''