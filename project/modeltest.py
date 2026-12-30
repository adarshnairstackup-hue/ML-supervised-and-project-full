
import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier, XGBRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


df = pd.read_csv(r"C:\Users\akhil\Downloads\ncd_combined_ml_dataset.csv")

print("Dataset Shape:", df.shape)
print(df.head())


def preprocessing(X):

    num_cols = X.select_dtypes(include=np.number).columns
    cat_cols = X.select_dtypes(exclude=np.number).columns

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

    return preprocessor


def classification(data, target, drop_cols, title):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)

    X = data.drop(columns=drop_cols)
    Y = data[target]

    encoder = LabelEncoder()
    Y = encoder.fit_transform(Y)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y,
        test_size=0.2,
        random_state=42,
        stratify=Y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced"
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "SVM": SVC(
            kernel="rbf",
            class_weight="balanced"
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=7,
            min_child_samples=50,
            reg_lambda=2,
            reg_alpha=1,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            class_weight="balanced",
            random_state=42,
            verbosity=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2,
            reg_alpha=1,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    for name, model in models.items():

        start = time.time()

        pipeline = Pipeline([
            ("preprocessor", preprocessing(X_train)),
            ("model", model)
        ])

        pipeline.fit(X_train, Y_train)

        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)

        train_f1 = f1_score(Y_train, train_pred, average="macro")
        test_f1 = f1_score(Y_test, test_pred, average="macro")

        accuracy = accuracy_score(Y_test, test_pred)
        precision = precision_score(Y_test, test_pred, average="macro", zero_division=0)
        recall = recall_score(Y_test, test_pred, average="macro", zero_division=0)
        balanced_acc = balanced_accuracy_score(Y_test, test_pred)

        f1_gap = train_f1 - test_f1

        end = time.time()

        results.append({
            "Model": name,
            "Train Accuracy": accuracy_score(Y_train, train_pred),
            "Test Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "Macro F1": test_f1,
            "Balanced Accuracy": balanced_acc,
            "F1 Gap": f1_gap,
            "Time": end - start
        })

        print("\n", name)
        print("-" * 50)

        print("Train Accuracy:", round(accuracy_score(Y_train, train_pred), 4))
        print("Test Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("Macro F1:", round(test_f1, 4))
        print("Balanced Accuracy:", round(balanced_acc, 4))
        print("F1 Gap:", round(f1_gap, 4))
        print("Time:", round(end - start, 2), "seconds")

        print("\nConfusion Matrix:")
        print(confusion_matrix(Y_test, test_pred))

        print("\nClassification Report:")
        print(classification_report(
            Y_test,
            test_pred,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_.astype(str),
            zero_division=0
        ))

    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(results_df.sort_values(by="Macro F1", ascending=False).to_string(index=False))

    return results_df


def regression(data, target, drop_cols, title):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)

    X = data.drop(columns=drop_cols)
    Y = data[target]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=4,
            min_samples_leaf=5,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "SVR": SVR(
            kernel="rbf"
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2,
            reg_alpha=1,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    for name, model in models.items():

        start = time.time()

        pipeline = Pipeline([
            ("preprocessor", preprocessing(X_train)),
            ("model", model)
        ])

        pipeline.fit(X_train, Y_train)

        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)

        train_r2 = r2_score(Y_train, train_pred)
        test_r2 = r2_score(Y_test, test_pred)

        mae = mean_absolute_error(Y_test, test_pred)
        rmse = np.sqrt(mean_squared_error(Y_test, test_pred))

        r2_gap = train_r2 - test_r2

        end = time.time()

        results.append({
            "Model": name,
            "Train R2": train_r2,
            "Test R2": test_r2,
            "MAE": mae,
            "RMSE": rmse,
            "R2 Gap": r2_gap,
            "Time": end - start
        })

        print("\n", name)
        print("-" * 50)

        print("Train R2:", round(train_r2, 4))
        print("Test R2:", round(test_r2, 4))
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2 Gap:", round(r2_gap, 4))
        print("Time:", round(end - start, 2), "seconds")

    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(results_df.sort_values(by="Test R2", ascending=False).to_string(index=False))

    return results_df


bp_features = [
    "systolic_bp_mmhg",
    "diastolic_bp_mmhg",
    "hypertension_status",
    "on_antihypertensive"
]


df["cvd_risk_category"] = df["cvd_risk_category"].replace({
    "very_high": "high"
})


cvd_classification_results = classification(
    df,
    "cvd_risk_category",
    ["id", "cvd_risk_category", "cvd_risk_10yr_pct"],
    "CVD RISK CATEGORY - CLASSIFICATION"
)


diabetes_3class_results = classification(
    df,
    "diabetes_status",
    ["id", "diabetes_status"],
    "DIABETES - 3 CLASSES - ALL FEATURES"
)


df_diabetes_no_bp = df.drop(
    columns=bp_features
)


diabetes_no_bp_results = classification(
    df_diabetes_no_bp,
    "diabetes_status",
    ["id", "diabetes_status"],
    "DIABETES - 3 CLASSES - WITHOUT BP FEATURES"
)


cvd_regression_results = regression(
    df,
    "cvd_risk_10yr_pct",
    ["id", "cvd_risk_category", "cvd_risk_10yr_pct"],
    "CVD 10 YEAR RISK - REGRESSION"
)
