# 1. XGBoost — CVD risk category classification.
# 2. LightGBM — Diabetes status classification.
# 3. Random Forest — CVD 10-year risk regression.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score

from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from lightgbm import LGBMClassifier,LGBMRegressor
from xgboost import XGBClassifier,XGBRegressor

from sklearn.preprocessing import StandardScaler,OneHotEncoder,label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    average_precision_score,
    ConfusionMatrixDisplay
)
df = pd.read_csv(r"C:\Stackup\ML\project\ncd_combined_ml_dataset.csv")

df["cvd_risk_category"] = df["cvd_risk_category"].replace(
    ["high", "very_high"], "high"
)

df["multiclass_diabetes_status"] = df["diabetes_status"].replace(
    ["normal", "prediabetes", "diabetes"], [0, 1, 2]
).astype(int)

df["multiclass_cvd_risk_category"] = df["cvd_risk_category"].replace(
    ["low", "moderate", "high"], [0, 1, 2]
).astype(int)

cleaned_df = df.drop(columns=[
    "multiclass_diabetes_status",
    "multiclass_cvd_risk_category",
    "cvd_risk_category",
    "cvd_risk_10yr_pct",
    "diabetes_status",
    "id",
    "source_file"
])

class models():
    def __init__(self,df,cleaned_df):
        self.df=df
        self.cleaned_df = cleaned_df
        self.categorical_features = [
            "sex", "bmi_category", "smoking_status",
            "alcohol_use", "physical_activity",
            "hypertension_status", "ncd_burden_group"
        ]

        self.numerical_features = [
            "age_years", "bmi", "waist_circumference_cm",
            "central_obesity", "family_history_diabetes",
            "family_history_cvd", "systolic_bp_mmhg",
            "diastolic_bp_mmhg", "fasting_glucose_mgdl",
            "hba1c_pct", "total_cholesterol_mgdl",
            "hdl_mgdl", "ldl_mgdl", "triglycerides_mgdl",
            "on_antihypertensive", "on_antidiabetic", "on_statin"
        ]
    def data_preprocessign(self):
        print("\n" + "-"*15 + " DATASET SHAPE " + "-"*15)
        print(self.df.shape)

        print("\n" + "-"*15 + " DUPLICATE VALUES " + "-"*15)
        print(self.df.duplicated().sum())

        print("\n" + "-"*15 + " NULL VALUES " + "-"*15)
        print(self.df.isnull().sum())

        print("\n" + "-"*15 + " ORIGINAL DATAFRAME INFO " + "-"*15)
        self.df.info()

        print("\n" + "-"*15 + " CLEANED DATAFRAME INFO " + "-"*15)
        self.cleaned_df.info()
    def data_visualization(self):
    
        plt.figure(figsize=(18, 12))
        sns.heatmap(
            self.df.corr(numeric_only=True),
            annot=True,
            cmap="Blues",
            fmt=".2f",
            annot_kws={"size": 8}
        )

        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

        fig, axs = plt.subplots(2, 3, figsize=(18, 10))

        sns.countplot(data=self.df, x="diabetes_status", ax=axs[0, 0])
        axs[0, 0].set_title("Diabetes Status")

        sns.countplot(data=self.df, x="cvd_risk_category", ax=axs[0, 1])
        axs[0, 1].set_title("CVD Risk Category")

        sns.histplot(data=self.df, x="cvd_risk_10yr_pct", kde=True, ax=axs[0, 2])
        axs[0, 2].set_title("CVD Risk 10-Year Percentage")

        sns.boxplot(data=self.df[[
            "age_years",
            "bmi",
            "systolic_bp_mmhg",
            "diastolic_bp_mmhg",
            "cvd_risk_10yr_pct"
        ]], ax=axs[1, 0])
        axs[1, 0].set_title("Numerical Feature Outliers")
        axs[1, 0].tick_params(axis="x", rotation=45)

        sns.scatterplot(
            data=self.df,
            x="age_years",
            y="cvd_risk_10yr_pct",
            hue="cvd_risk_category",
            ax=axs[1, 1]
        )
        axs[1, 1].set_title("Age vs CVD 10-Year Risk")

        axs[1, 2].axis("off")

        plt.tight_layout()
        plt.show()
    def model_diabetes(self):
        self.X=self.cleaned_df
        self.Y=self.df["multiclass_diabetes_status"]
        X_train,X_test,Y_train,Y_test=train_test_split(self.X,self.Y,random_state=42,test_size=0.2,stratify=self.Y)
        preprocessing = ColumnTransformer(transformers=[
            ("Categorical", OneHotEncoder(handle_unknown="ignore"), self.categorical_features),
            ("Numerical", StandardScaler(), self.numerical_features)
        ])
        # best_score = 0
        # best_params = {}

        # for n in [100, 200, 300]:
        #     for lr in [0.01, 0.05, 0.1]:
        #         for leaves in [15, 31, 50]:
        #             for depth in [5, 10, -1]:

        #                 model = Pipeline([
        #                     ("preprocessor", preprocessing),
        #                     ("lightgbm", LGBMClassifier(
        #                         n_estimators=n,
        #                         learning_rate=lr,
        #                         num_leaves=leaves,
        #                         max_depth=depth,
        #                         random_state=42,
        #                         verbosity=-1
        #                     ))
        #                 ])

        #                 model.fit(X_train, Y_train)

        #                 score = model.score(X_test, Y_test)

        #                 # print("Estimators:", n,
        #                 #     "Learning Rate:", lr,
        #                 #     "Leaves:", leaves,
        #                 #     "Depth:", depth,
        #                 #     "Accuracy:", score)

        #                 if score > best_score:
        #                     best_score = score
        #                     best_params = {
        #                         "n_estimators": n,
        #                         "learning_rate": lr,
        #                         "num_leaves": leaves,
        #                         "max_depth": depth
        #                     }

        # print("\nBest Accuracy:", best_score)
        # print("Best Parameters:", best_params)
        self.model_lightgbm_d= Pipeline([
                            ("preprocessor", preprocessing),
                            ("lightgbm", LGBMClassifier(
                                n_estimators=300,
                                learning_rate=0.1,
                                num_leaves=15,
                                max_depth=-1,
                                random_state=42,
                                verbosity=-1
                            ))
                        ]).fit(X_train,Y_train)
        joblib.dump(self.model_lightgbm_d, "lightgbm_diabetes.pkl")
        self.ypred_lightgbm_d=self.model_lightgbm_d.predict(X_test)
        self.accuracy_lightgbm_d=round(accuracy_score(Y_test,self.ypred_lightgbm_d)*100,5)
        print("\n" + "-"*15 + " LIGHTBGM MODEL " + "-"*15)
        print("Accuracy : ",self.accuracy_lightgbm_d,"%")
        self.CR_lightgbm_d=classification_report(Y_test,self.ypred_lightgbm_d,target_names=["normal", "prediabetes", "diabetes"])
        print(self.CR_lightgbm_d)
        cm_lightgbm_d=confusion_matrix(Y_test,self.ypred_lightgbm_d)


        # best_score = 0
        # best_params = {}
        # for n in [100, 200, 300, 400, 500]:
        #     for depth in [3, 5, 7, 9]:
        #         for lr in [0.01, 0.05, 0.1, 0.2]:
        #             model=model = Pipeline([
        #                     ("preprocessor", preprocessing),
        #                     ("xgboost", XGBClassifier(
        #                         n_estimators=n,
        #                         learning_rate=lr,
        #                         max_depth=depth,
        #                         random_state=42,
        #                         verbosity=0
        #                     ))
        #                 ])
        #             model.fit(X_train, Y_train)

        #             score = model.score(X_test, Y_test)

        #             print("Estimators:", n,
        #                 "Learning Rate:", lr,
        #                 "Depth:", depth,
        #                 "Accuracy:", score)

        #             if score > best_score:
        #                 best_score = score
        #                 best_params = {
        #                     "n_estimators": n,
        #                     "learning_rate": lr,
        #                     "max_depth": depth
        #                 }

        # print("\nBest Accuracy:", best_score)
        # print("Best Parameters:", best_params)
        self.model_xg_d= Pipeline([
                                    ("preprocessor", preprocessing),
                                    ("Xgboost", XGBClassifier(
                                        n_estimators=300,
                                        learning_rate=0.2,
                                        max_depth=7,
                                        random_state=42,
                                        verbosity=0
                                    ))
                                ]).fit(X_train,Y_train)
        joblib.dump(self.model_xg_d, "xgboost_diabetes.pkl")
        self.ypred_xg_d=self.model_xg_d.predict(X_test)
        self.accuracy_xg_d=round(accuracy_score(Y_test,self.ypred_xg_d)*100,5)
        print("\n" + "-"*15 + " XGBOOST MODEL " + "-"*15)
        print("Accuracy : ",self.accuracy_xg_d,"%")
        self.CR_xg_d=classification_report(Y_test,self.ypred_xg_d,target_names=["normal", "prediabetes", "diabetes"])
        print(self.CR_xg_d)
        cm_xg_d=confusion_matrix(Y_test,self.ypred_xg_d)


        # best_score = 0
        # best_params = {}
        # for n in [100, 200, 300, 400, 500]:
        #     model=model = Pipeline([
        #                     ("preprocessor", preprocessing),
        #                     ("random", RandomForestClassifier(
        #                         n_estimators=n,
        #                         random_state=42,
        #                     ))
        #                 ])
        #     model.fit(X_train, Y_train)
        #     score = model.score(X_test, Y_test)
        #     print("Estimators:", n,
        #         "Accuracy:", score)

        #     if score > best_score:
        #         best_score = score
        #         best_params = {
        #             "n_estimators": n,
        #         }

        # print("\nBest Accuracy:", best_score)
        # print("Best Parameters:", best_params)
        self.model_random_d= Pipeline([
            ("preprocessor", preprocessing),
            ("Random", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
            ))
        ]).fit(X_train,Y_train)
        joblib.dump(self.model_random_d, "random_forest_diabetes.n")
        self.ypred_random_d=self.model_random_d.predict(X_test)
        self.accuracy_random_d=round(accuracy_score(Y_test,self.ypred_random_d)*100,5)
        print("\n" + "-"*15 + " RANDOM FOREST MODEL " + "-"*15)
        print("Accuracy : ",self.accuracy_random_d,"%")
        self.CR_random_d=classification_report(Y_test,self.ypred_random_d,target_names=["normal", "prediabetes", "diabetes"])
        print(self.CR_random_d)
        cm_random_d=confusion_matrix(Y_test,self.ypred_random_d)
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))

        ConfusionMatrixDisplay(
            confusion_matrix=cm_lightgbm_d,
            display_labels=["Normal", "Prediabetes", "Diabetes"]
        ).plot(cmap="Blues", ax=ax[0])

        ax[0].set_title("LightGBM")

        ConfusionMatrixDisplay(
            confusion_matrix=cm_xg_d,
            display_labels=["Normal", "Prediabetes", "Diabetes"]
        ).plot(cmap="Blues", ax=ax[1])

        ax[1].set_title("XGBoost")
        ConfusionMatrixDisplay(
            confusion_matrix=cm_random_d,
            display_labels=["Normal", "Prediabetes", "Diabetes"]
        ).plot(cmap="Blues", ax=ax[2])
        ax[2].set_title("Random Forest")
        fig.suptitle("Diabetes Classification Model Confusion Matrix Comparison", fontsize=16)
        plt.tight_layout()
        plt.show()
        feature_names=self.model_lightgbm_d.named_steps["preprocessor"].get_feature_names_out()
        models=[
                ("LightGBM", self.model_lightgbm_d),
                ("XGBoost", self.model_xg_d),
                ("Random Forest", self.model_random_d)
            ]
        fig, ax = plt.subplots(1, 3, figsize=(20, 6))
        for i,(name,model) in enumerate(models):
            importance=model[-1].feature_importances_
            importance_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importance
                }).sort_values("Importance", ascending=False).head(10)
            ax[i].barh(importance_df["Feature"], importance_df["Importance"])
            ax[i].invert_yaxis()
            ax[i].set_title(name)
        fig.suptitle("Diabetes - Feature Importance Comparison")
        plt.tight_layout()
        plt.show()


        Y_test_bin=label_binarize(Y_test,classes=[0,1,2])
        models = [
                ("LightGBM", self.model_lightgbm_d),
                ("XGBoost", self.model_xg_d),
                ("Random Forest", self.model_random_d)
                ]
        fig, ax = plt.subplots(1, 3, figsize=(20, 6))
        for i,(name,model) in enumerate(models):
            yprob = model.predict_proba(X_test)
            for j,class_name in enumerate(["Normal", "Prediabetes", "Diabetes"]):
                fpr,tpr,thresholds=roc_curve(Y_test_bin[:, j], yprob[:, j])
                roc_auc = auc(fpr, tpr)
                ax[i].plot(fpr, tpr, label=class_name + " (AUC = " + str(round(roc_auc, 3)) + ")")
            ax[i].plot([0, 1], [0, 1], linestyle="--", color="black")
            ax[i].set_title(name)
            ax[i].set_xlabel("False Positive Rate")
            ax[i].set_ylabel("True Positive Rate")
            ax[i].legend()
        fig.suptitle("Diabetes Classification - ROC Curve Comparison", fontsize=16)
        plt.tight_layout()
        plt.show()


        Y_test_bin = label_binarize(Y_test, classes=[0, 1, 2])
        models = [
            ("LightGBM", self.model_lightgbm_d),
            ("XGBoost", self.model_xg_d),
            ("Random Forest", self.model_random_d)
        ]
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        for i, (name, model) in enumerate(models):
            yprob = model.predict_proba(X_test)
            for j, class_name in enumerate(["Normal", "Prediabetes", "Diabetes"]):
                precision, recall, thresholds = precision_recall_curve(
                    Y_test_bin[:, j], yprob[:, j]
                )
                ap_score = average_precision_score(Y_test_bin[:, j], yprob[:, j])
                ax[i].plot(
                    recall, precision,
                    label=class_name + " (AP = " + str(round(ap_score, 3)) + ")"
                )
            ax[i].set_title(name)
            ax[i].set_xlabel("Recall")
            ax[i].set_ylabel("Precision")
            ax[i].legend()
        fig.suptitle("Diabetes Classification - Precision Recall Curve Comparison", fontsize=16)
        plt.tight_layout()
        plt.show()
        accuracy_df = pd.DataFrame({
        "Model": ["LightGBM", "XGBoost", "Random Forest"],
        "Accuracy": [
            self.accuracy_lightgbm_d,
            self.accuracy_xg_d,
            self.accuracy_random_d
            ]
        })

        print("\nDiabetes Model Accuracy Comparison")
        print(accuracy_df.to_string(index=False))
        model_accuracy = {
        "Random Forest": self.accuracy_random_d,
        "XGBoost": self.accuracy_xg_d,
        "LightGBM": self.accuracy_lightgbm_d
        }

        model_accuracy = sorted(model_accuracy.items(), key=lambda x: x[1], reverse=True)

        print("Best Model:", model_accuracy[0][0])
        print("Accuracy:", model_accuracy[0][1] , "%")
    def model_cvd_class(self):
        self.X=self.cleaned_df
        self.Y=self.df["multiclass_cvd_risk_category"]
        X_train,X_test,Y_train,Y_test=train_test_split(self.X,self.Y,random_state=42,test_size=0.2,stratify=self.Y)
        preprocessing = ColumnTransformer(transformers=[
            ("Categorical", OneHotEncoder(handle_unknown="ignore"), self.categorical_features),
            ("Numerical", StandardScaler(), self.numerical_features)
        ])
        # best_score = 0
        # best_params = {}

        # for n in [100, 200, 300]:
        #     for lr in [0.01, 0.05, 0.1]:
        #         for leaves in [15, 31, 50]:
        #             for depth in [5, 10, -1]:

        #                 model = Pipeline([
        #                     ("preprocessor", preprocessing),
        #                     ("lightgbm", LGBMClassifier(
        #                         n_estimators=n,
        #                         learning_rate=lr,
        #                         num_leaves=leaves,
        #                         max_depth=depth,
        #                         random_state=42,
        #                         verbosity=-1
        #                     ))
        #                 ])

        #                 model.fit(X_train, Y_train)

        #                 score = model.score(X_test, Y_test)

        #                 print("Estimators:", n,
        #                     "Learning Rate:", lr,
        #                     "Leaves:", leaves,
        #                     "Depth:", depth,
        #                     "Accuracy:", score)

        #                 if score > best_score:
        #                     best_score = score
        #                     best_params = {
        #                         "n_estimators": n,
        #                         "learning_rate": lr,
        #                         "num_leaves": leaves,
        #                         "max_depth": depth
        #                     }

        # print("\nBest Accuracy:", best_score)
        # print("Best Parameters:", best_params)
        self.model_lightgbm_cvdc= Pipeline([
                            ("preprocessor", preprocessing),
                            ("lightgbm", LGBMClassifier(
                                n_estimators=300,
                                learning_rate=0.1,
                                num_leaves=50,
                                max_depth=10,
                                random_state=42,
                                verbosity=-1
                            ))
                        ]).fit(X_train,Y_train)
        joblib.dump(self.model_lightgbm_cvdc, "lightgbm_cvd_class.pkl")
        self.ypred_lightgbm_cvdc=self.model_lightgbm_cvdc.predict(X_test)
        self.accuracy_lightgbm_cvdc=round(accuracy_score(Y_test,self.ypred_lightgbm_cvdc)*100,5)
        print("\n" + "-"*15 + " LIGHTBGM MODEL " + "-"*15)
        print("Accuracy : ",self.accuracy_lightgbm_cvdc,"%")
        self.CR_lightgbm_cvdc=classification_report(Y_test,self.ypred_lightgbm_cvdc,target_names=["Low", "Medium", "High"])
        print(self.CR_lightgbm_cvdc)
        cm_lightgbm_cvdc=confusion_matrix(Y_test,self.ypred_lightgbm_cvdc)


        # best_score = 0
        # best_params = {}
        # for n in [100, 200, 300, 400, 500]:
        #     for depth in [3, 5, 7, 9]:
        #         for lr in [0.01, 0.05, 0.1, 0.2]:
        #             model=model = Pipeline([
        #                     ("preprocessor", preprocessing),
        #                     ("xgboost", XGBClassifier(
        #                         n_estimators=n,
        #                         learning_rate=lr,
        #                         max_depth=depth,
        #                         random_state=42,
        #                         verbosity=0
        #                     ))
        #                 ])
        #             model.fit(X_train, Y_train)

        #             score = model.score(X_test, Y_test)

        #             print("Estimators:", n,
        #                 "Learning Rate:", lr,
        #                 "Depth:", depth,
        #                 "Accuracy:", score)

        #             if score > best_score:
        #                 best_score = score
        #                 best_params = {
        #                     "n_estimators": n,
        #                     "learning_rate": lr,
        #                     "max_depth": depth
        #                 }

        # print("\nBest Accuracy:", best_score)
        # print("Best Parameters:", best_params)
        self.model_xg_cvdc= Pipeline([
                                    ("preprocessor", preprocessing),
                                    ("Xgboost", XGBClassifier(
                                        n_estimators=200,
                                        learning_rate=0.2,
                                        max_depth=9,
                                        random_state=42,
                                        verbosity=0
                                    ))
                                ]).fit(X_train,Y_train)
        joblib.dump(self.model_xg_cvdc, "xgboost_cvd_class.pkl")
        self.ypred_xg_cvdc=self.model_xg_cvdc.predict(X_test)
        self.accuracy_xg_cvdc=round(accuracy_score(Y_test,self.ypred_xg_cvdc)*100,5)
        print("\n" + "-"*15 + " XGBOOST MODEL " + "-"*15)
        print("Accuracy : ",self.accuracy_xg_cvdc,"%")
        self.CR_xg_cvdc=classification_report(Y_test,self.ypred_xg_cvdc,target_names=["Low", "Medium", "High"])
        print(self.CR_xg_cvdc)
        cm_xg_cvdc=confusion_matrix(Y_test,self.ypred_xg_cvdc)


        # best_score = 0
        # best_params = {}
        # for n in [100, 200, 300, 400, 500]:
        #     model=model = Pipeline([
        #                     ("preprocessor", preprocessing),
        #                     ("random", RandomForestClassifier(
        #                         n_estimators=n,
        #                         random_state=42,
        #                     ))
        #                 ])
        #     model.fit(X_train, Y_train)
        #     score = model.score(X_test, Y_test)
        #     print("Estimators:", n,
        #         "Accuracy:", score)

        #     if score > best_score:
        #         best_score = score
        #         best_params = {
        #             "n_estimators": n,
        #         }

        # print("\nBest Accuracy:", best_score)
        # print("Best Parameters:", best_params)
        self.model_random_cvdc= Pipeline([
            ("preprocessor", preprocessing),
            ("Random", RandomForestClassifier(
                n_estimators=300,
                random_state=42,
            ))
        ]).fit(X_train,Y_train)
        joblib.dump(self.model_random_cvdc, "random_forest_cvd_class.pkl")
        self.ypred_random_cvdc=self.model_random_cvdc.predict(X_test)
        self.accuracy_random_cvdc=round(accuracy_score(Y_test,self.ypred_random_cvdc)*100,5)
        print("\n" + "-"*15 + " RANDOM FOREST MODEL " + "-"*15)
        print("Accuracy : ",self.accuracy_random_cvdc,"%")
        self.CR_random_cvdc=classification_report(Y_test,self.ypred_random_cvdc,target_names=["Low", "Medium", "High"])
        print(self.CR_random_cvdc)
        cm_random_cvdc=confusion_matrix(Y_test,self.ypred_random_cvdc)
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))

        ConfusionMatrixDisplay(
            confusion_matrix=cm_lightgbm_cvdc,
            display_labels=["Low", "Medium", "High"]
        ).plot(cmap="Blues", ax=ax[0])

        ax[0].set_title("LightGBM")

        ConfusionMatrixDisplay(
            confusion_matrix=cm_xg_cvdc,
            display_labels=["Low", "Medium", "High"]
        ).plot(cmap="Blues", ax=ax[1])

        ax[1].set_title("XGBoost")
        ConfusionMatrixDisplay(
            confusion_matrix=cm_random_cvdc,
            display_labels=["Low", "Medium", "High"]
        ).plot(cmap="Blues", ax=ax[2])
        ax[2].set_title("Random Forest")
        fig.suptitle("CVD risk category classification Model Confusion Matrix Comparison", fontsize=16)
        plt.tight_layout()
        plt.show()
        feature_names=self.model_lightgbm_cvdc.named_steps["preprocessor"].get_feature_names_out()
        models=[
                ("LightGBM", self.model_lightgbm_cvdc),
                ("XGBoost", self.model_xg_cvdc),
                ("Random Forest", self.model_random_cvdc)
            ]
        fig, ax = plt.subplots(1, 3, figsize=(20, 6))
        for i,(name,model) in enumerate(models):
            importance=model[-1].feature_importances_
            importance_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importance
                }).sort_values("Importance", ascending=False).head(10)
            ax[i].barh(importance_df["Feature"], importance_df["Importance"])
            ax[i].invert_yaxis()
            ax[i].set_title(name)
        fig.suptitle("CVD risk category classification - Feature Importance Comparison")
        plt.tight_layout()
        plt.show()


        Y_test_bin=label_binarize(Y_test,classes=[0,1,2])
        models = [
                ("LightGBM", self.model_lightgbm_cvdc),
                ("XGBoost", self.model_xg_cvdc),
                ("Random Forest", self.model_random_cvdc)
                ]
        fig, ax = plt.subplots(1, 3, figsize=(20, 6))
        for i,(name,model) in enumerate(models):
            yprob = model.predict_proba(X_test)
            for j,class_name in enumerate(["Low", "Medium", "High"]):
                fpr,tpr,thresholds=roc_curve(Y_test_bin[:, j], yprob[:, j])
                roc_auc = auc(fpr, tpr)
                ax[i].plot(fpr, tpr, label=class_name + " (AUC = " + str(round(roc_auc, 3)) + ")")
            ax[i].plot([0, 1], [0, 1], linestyle="--", color="black")
            ax[i].set_title(name)
            ax[i].set_xlabel("False Positive Rate")
            ax[i].set_ylabel("True Positive Rate")
            ax[i].legend()
        fig.suptitle("CVD risk category classification - ROC Curve Comparison", fontsize=16)
        plt.tight_layout()
        plt.show()


        Y_test_bin = label_binarize(Y_test, classes=[0, 1, 2])
        models = [
            ("LightGBM", self.model_lightgbm_cvdc),
            ("XGBoost", self.model_xg_cvdc),
            ("Random Forest", self.model_random_cvdc)
        ]
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        for i, (name, model) in enumerate(models):
            yprob = model.predict_proba(X_test)
            for j, class_name in enumerate(["Low", "Medium", "High"]):
                precision, recall, thresholds = precision_recall_curve(
                    Y_test_bin[:, j], yprob[:, j]
                )
                ap_score = average_precision_score(Y_test_bin[:, j], yprob[:, j])
                ax[i].plot(
                    recall, precision,
                    label=class_name + " (AP = " + str(round(ap_score, 3)) + ")"
                )
            ax[i].set_title(name)
            ax[i].set_xlabel("Recall")
            ax[i].set_ylabel("Precision")
            ax[i].legend()
        fig.suptitle("CVD risk category classification - Precision Recall Curve Comparison", fontsize=16)
        plt.tight_layout()
        plt.show()

        accuracy_df = pd.DataFrame({
        "Model": ["LightGBM", "XGBoost", "Random Forest"],
        "Accuracy": [
            self.accuracy_lightgbm_cvdc,
            self.accuracy_xg_cvdc,
            self.accuracy_random_cvdc
            ]
        })

        print("\nCVD risk category classification Model Accuracy Comparison")
        print(accuracy_df.to_string(index=False))
        model_accuracy = {
        "Random Forest": self.accuracy_random_cvdc,
        "XGBoost": self.accuracy_xg_cvdc,
        "LightGBM": self.accuracy_lightgbm_cvdc
        }

        model_accuracy = sorted(model_accuracy.items(), key=lambda x: x[1], reverse=True)

        print("Best Model:", model_accuracy[0][0])
        print("Accuracy:", model_accuracy[0][1] , "%")

    def model_cvd_regression(self):
        self.X=self.cleaned_df
        self.Y=self.df["cvd_risk_10yr_pct"]
        X_train,X_test,Y_train,Y_test=train_test_split(self.X,self.Y,random_state=42,test_size=0.2)
        preprocessing = ColumnTransformer(transformers=[
            ("Categorical", OneHotEncoder(handle_unknown="ignore"), self.categorical_features),
            ("Numerical", "passthrough", self.numerical_features)
        ])
        # best_score = float("-inf")
        # best_params = {}

        # for n in [100, 200, 300]:
        #     for lr in [0.01, 0.05, 0.1]:
        #         for leaves in [15, 31, 50]:
        #             for depth in [5, 10, -1]:

        #                 model = Pipeline([
        #                     ("preprocessor", preprocessing),
        #                     ("lightgbm", LGBMRegressor(
        #                         n_estimators=n,
        #                         learning_rate=lr,
        #                         num_leaves=leaves,
        #                         max_depth=depth,
        #                         random_state=42,
        #                         verbosity=-1
        #                     ))
        #                 ])

        #                 model.fit(X_train, Y_train)

        #                 score = model.score(X_test, Y_test)

        #                 print("Estimators:", n,
        #                     "Learning Rate:", lr,
        #                     "Leaves:", leaves,
        #                     "Depth:", depth,
        #                     "R2 Score:", score)

        #                 if score > best_score:
        #                     best_score = score
        #                     best_params = {
        #                         "n_estimators": n,
        #                         "learning_rate": lr,
        #                         "num_leaves": leaves,
        #                         "max_depth": depth
        #                     }

        # print("\nBest R2 Score:", best_score)
        # print("Best Parameters:", best_params)
        self.model_lightgbm_cvdr=Pipeline([
                                ("preprocessor", preprocessing),
                                ("lightgbm", LGBMRegressor(
                                    n_estimators=300,
                                    learning_rate=0.1,
                                    num_leaves=50,
                                    max_depth=-1,
                                    random_state=42,
                                    verbosity=-1
                                ))
                            ]).fit(X_train,Y_train)
        joblib.dump(self.model_lightgbm_cvdr, "lightgbm_cvd_regression.pkl")
        self.ypred_lightgbm_cvdr=self.model_lightgbm_cvdr.predict(X_test)
        print("\n" + "-"*15 + " LIGHTGBM REGRESSION MODEL " + "-"*15)
        self.r2_lightgbm_cvdr = r2_score(Y_test, self.ypred_lightgbm_cvdr)
        self.mae_lightgbm_cvdr = mean_absolute_error(Y_test, self.ypred_lightgbm_cvdr)
        self.mse_lightgbm_cvdr = mean_squared_error(Y_test, self.ypred_lightgbm_cvdr)
        self.rmse_lightgbm_cvdr = np.sqrt(self.mse_lightgbm_cvdr)
        print("R2 Score : ", self.r2_lightgbm_cvdr)
        print("MAE : ", self.mae_lightgbm_cvdr)
        print("MSE : ", self.mse_lightgbm_cvdr)
        print("RMSE : ", self.rmse_lightgbm_cvdr)
        # best_score = float("-inf")
        # best_params = {}

        # for n in [100, 200, 300, 400, 500]:
        #     for depth in [3, 5, 7, 9]:
        #         for lr in [0.01, 0.05, 0.1, 0.2]:

        #             model = Pipeline([
        #                 ("preprocessor", preprocessing),
        #                 ("xgboost", XGBRegressor(
        #                     n_estimators=n,
        #                     learning_rate=lr,
        #                     max_depth=depth,
        #                     random_state=42,
        #                     verbosity=0
        #                 ))
        #             ])

        #             model.fit(X_train, Y_train)

        #             score = model.score(X_test, Y_test)

        #             print("Estimators:", n,
        #                 "Learning Rate:", lr,
        #                 "Depth:", depth,
        #                 "R2 Score:", score)

        #             if score > best_score:
        #                 best_score = score
        #                 best_params = {
        #                     "n_estimators": n,
        #                     "learning_rate": lr,
        #                     "max_depth": depth
        #                 }

        # print("\nBest R2 Score:", best_score)
        # print("Best Parameters:", best_params)
        self.model_xg_cvdr = Pipeline([
            ("preprocessor", preprocessing),
            ("Xgboost", XGBRegressor(
                n_estimators=500,
                learning_rate=0.2,
                max_depth=9,
                random_state=42,
                verbosity=0
            ))
        ]).fit(X_train, Y_train)
        joblib.dump(self.model_xg_cvdr, "xgboost_cvd_regression.pkl")
        self.ypred_xg_cvdr = self.model_xg_cvdr.predict(X_test)
        print("\n" + "-"*15 + " XGBOOST REGRESSION MODEL " + "-"*15)
        self.r2_xg_cvdr = r2_score(Y_test, self.ypred_xg_cvdr)
        self.mae_xg_cvdr = mean_absolute_error(Y_test, self.ypred_xg_cvdr)
        self.mse_xg_cvdr = mean_squared_error(Y_test, self.ypred_xg_cvdr)
        self.rmse_xg_cvdr = np.sqrt(self.mse_xg_cvdr)
        print("R2 Score : ", self.r2_xg_cvdr)
        print("MAE : ", self.mae_xg_cvdr)
        print("MSE : ", self.mse_xg_cvdr)
        print("RMSE : ", self.rmse_xg_cvdr)
        # best_score = float("-inf")
        # best_params = {}

        # for n in [100, 200, 300, 400, 500]:

        #     model = Pipeline([
        #         ("preprocessor", preprocessing),
        #         ("random", RandomForestRegressor(
        #             n_estimators=n,
        #             random_state=42
        #         ))
        #     ])

        #     model.fit(X_train, Y_train)

        #     score = model.score(X_test, Y_test)

        #     print("Estimators:", n,
        #         "R2 Score:", score)

        #     if score > best_score:
        #         best_score = score
        #         best_params = {
        #             "n_estimators": n
        #         }

        # print("\nBest R2 Score:", best_score)
        # print("Best Parameters:", best_params)
        self.model_random_cvdr = Pipeline([
            ("preprocessor", preprocessing),
            ("Random", RandomForestRegressor(
                n_estimators=200,
                random_state=42
            ))
        ]).fit(X_train, Y_train)
        joblib.dump(self.model_random_cvdr, "random_forest_cvd_regression.pkl")
        self.ypred_random_cvdr = self.model_random_cvdr.predict(X_test)
        print("\n" + "-"*15 + " RANDOM FOREST REGRESSION MODEL " + "-"*15)
        self.r2_random_cvdr = r2_score(Y_test, self.ypred_random_cvdr)
        self.mae_random_cvdr = mean_absolute_error(Y_test, self.ypred_random_cvdr)
        self.mse_random_cvdr = mean_squared_error(Y_test, self.ypred_random_cvdr)
        self.rmse_random_cvdr = np.sqrt(self.mse_random_cvdr)
        print("R2 Score : ", self.r2_random_cvdr)
        print("MAE : ", self.mae_random_cvdr)
        print("MSE : ", self.mse_random_cvdr)
        print("RMSE : ", self.rmse_random_cvdr)

        fig, ax = plt.subplots(3, 3, figsize=(20, 17))

        ax[0, 0].scatter(Y_test, self.ypred_lightgbm_cvdr, alpha=0.2, s=10)
        ax[0, 0].plot([Y_test.min(), Y_test.max()],
                    [Y_test.min(), Y_test.max()], color="red", linestyle="--")
        ax[0, 0].set_title("LightGBM")
        ax[0, 0].set_xlabel("Actual")
        ax[0, 0].set_ylabel("Predicted")

        ax[0, 1].scatter(Y_test, self.ypred_xg_cvdr, alpha=0.2, s=10)
        ax[0, 1].plot([Y_test.min(), Y_test.max()],
                    [Y_test.min(), Y_test.max()], color="red", linestyle="--")
        ax[0, 1].set_title("XGBoost")
        ax[0, 1].set_xlabel("Actual")
        ax[0, 1].set_ylabel("Predicted")

        ax[0, 2].scatter(Y_test, self.ypred_random_cvdr, alpha=0.2, s=10)
        ax[0, 2].plot([Y_test.min(), Y_test.max()],
                    [Y_test.min(), Y_test.max()], color="red", linestyle="--")
        ax[0, 2].set_title("Random Forest")
        ax[0, 2].set_xlabel("Actual")
        ax[0, 2].set_ylabel("Predicted")


        ax[1, 0].scatter(self.ypred_lightgbm_cvdr, Y_test - self.ypred_lightgbm_cvdr, alpha=0.2, s=10)
        ax[1, 0].axhline(y=0, color="red", linestyle="--")
        ax[1, 0].set_title("LightGBM")
        ax[1, 0].set_xlabel("Predicted")
        ax[1, 0].set_ylabel("Residuals")

        ax[1, 1].scatter(self.ypred_xg_cvdr, Y_test - self.ypred_xg_cvdr, alpha=0.2, s=10)
        ax[1, 1].axhline(y=0, color="red", linestyle="--")
        ax[1, 1].set_title("XGBoost")
        ax[1, 1].set_xlabel("Predicted")
        ax[1, 1].set_ylabel("Residuals")

        ax[1, 2].scatter(self.ypred_random_cvdr, Y_test - self.ypred_random_cvdr, alpha=0.2, s=10)
        ax[1, 2].axhline(y=0, color="red", linestyle="--")
        ax[1, 2].set_title("Random Forest")
        ax[1, 2].set_xlabel("Predicted")
        ax[1, 2].set_ylabel("Residuals")


        model_names = ["LightGBM", "XGBoost", "Random Forest"]

        r2_scores = [
            self.r2_lightgbm_cvdr,
            self.r2_xg_cvdr,
            self.r2_random_cvdr
        ]

        mae_scores = [
            self.mae_lightgbm_cvdr,
            self.mae_xg_cvdr,
            self.mae_random_cvdr
        ]

        rmse_scores = [
            self.rmse_lightgbm_cvdr,
            self.rmse_xg_cvdr,
            self.rmse_random_cvdr
        ]

        ax[2, 0].bar(model_names, r2_scores)
        ax[2, 0].set_title("R2 Score Comparison")
        ax[2, 0].set_ylabel("R2 Score")
        ax[2, 0].tick_params(axis="x", rotation=20)

        ax[2, 1].bar(model_names, mae_scores)
        ax[2, 1].set_title("MAE Comparison")
        ax[2, 1].set_ylabel("MAE")
        ax[2, 1].tick_params(axis="x", rotation=20)

        ax[2, 2].bar(model_names, rmse_scores)
        ax[2, 2].set_title("RMSE Comparison")
        ax[2, 2].set_ylabel("RMSE")
        ax[2, 2].tick_params(axis="x", rotation=20)

        fig.suptitle("CVD 10-Year Risk Regression - Model Performance", fontsize=17)

        fig.text(0.5, 0.91, "Actual vs Predicted", ha="center", fontsize=14, weight="bold")
        fig.text(0.5, 0.61, "Residual Analysis", ha="center", fontsize=14, weight="bold")
        fig.text(0.5, 0.28, "Model Metric Comparison", ha="center", fontsize=14, weight="bold")

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.subplots_adjust(hspace=0.55, wspace=0.3)
        plt.show()


        feature_names = self.model_xg_cvdr[0].get_feature_names_out()

        lightgbm_importance = self.model_lightgbm_cvdr[-1].feature_importances_
        xgboost_importance = self.model_xg_cvdr[-1].feature_importances_
        random_importance = self.model_random_cvdr[-1].feature_importances_

        fig, ax = plt.subplots(1, 3, figsize=(20, 8))

        lightgbm_indices = np.argsort(lightgbm_importance)[-10:]
        xgboost_indices = np.argsort(xgboost_importance)[-10:]
        random_indices = np.argsort(random_importance)[-10:]

        ax[0].barh(feature_names[lightgbm_indices], lightgbm_importance[lightgbm_indices])
        ax[0].set_title("LightGBM")

        ax[1].barh(feature_names[xgboost_indices], xgboost_importance[xgboost_indices])
        ax[1].set_title("XGBoost")

        ax[2].barh(feature_names[random_indices], random_importance[random_indices])
        ax[2].set_title("Random Forest")

        fig.suptitle("CVD 10-Year Risk - Top 10 Feature Importance", fontsize=17)

        plt.tight_layout()
        plt.show()

        print("\nCVD 10-Year Risk Regression Model Comparison")
        
        model_accuracy = {
            "Random Forest": self.r2_random_cvdr,
            "XGBoost": self.r2_xg_cvdr,
            "LightGBM": self.r2_lightgbm_cvdr
        }

        model_accuracy = sorted(model_accuracy.items(), key=lambda x: x[1], reverse=True)

        print("Best Model:", model_accuracy[0][0])
        print("R2 Score:", model_accuracy[0][1])

    def user_input(self):
        data = {}

        print("\n========== Enter The Details ==========")

        categorical_features = [
            "sex", "bmi_category", "smoking_status",
            "alcohol_use", "physical_activity",
            "hypertension_status", "ncd_burden_group"
        ]

        numerical_features = [
            "age_years", "bmi", "waist_circumference_cm",
            "central_obesity", "family_history_diabetes",
            "family_history_cvd", "systolic_bp_mmhg",
            "diastolic_bp_mmhg", "fasting_glucose_mgdl",
            "hba1c_pct", "total_cholesterol_mgdl",
            "hdl_mgdl", "ldl_mgdl", "triglycerides_mgdl",
            "on_antihypertensive", "on_antidiabetic", "on_statin"
        ]

        for col in categorical_features:
            while True:
                value = input(f"{col} {list(self.df[col].unique())}: ")

                try:
                    float(value)
                    print("Invalid input! Please enter a category.")
                except ValueError:
                    if value not in self.df[col].astype(str).unique():
                        print("Invalid category! Choose from the displayed options.")
                    else:
                        data[col] = value
                        break

        for col in numerical_features:
            while True:
                value = input(
                    f"{col} ({self.df[col].min()} - {self.df[col].max()}): "
                )

                try:
                    data[col] = float(value)
                    break
                except ValueError:
                    print("Invalid input! Please enter a number.")

        self.new_data = pd.DataFrame([data])

        return self.new_data


    def prediction(self):

        # Diabetes Classification
        self.model_lightgbm_d = joblib.load("lightgbm_diabetes.pkl")
        self.model_xg_d = joblib.load("xgboost_diabetes.pkl")
        self.model_random_d = joblib.load("random_forest_diabetes.pkl")

        # CVD Risk Classification
        self.model_lightgbm_cvdc = joblib.load("lightgbm_cvd_class.pkl")
        self.model_xg_cvdc = joblib.load("xgboost_cvd_class.pkl")
        self.model_random_cvdc = joblib.load("random_forest_cvd_class.pkl")

        # CVD Risk Regression
        self.model_lightgbm_cvdr = joblib.load("lightgbm_cvd_regression.pkl")
        self.model_xg_cvdr = joblib.load("xgboost_cvd_regression.pkl")
        self.model_random_cvdr = joblib.load("random_forest_cvd_regression.pkl")

        diabetes_labels = {
            0: "Normal",
            1: "Prediabetes",
            2: "Diabetes"
        }

        cvd_labels = {
            0: "Low",
            1: "Moderate",
            2: "High"
        }

        while True:
            try:
                choice = int(input(
                    "\n========== Prediction Menu =========="
                    "\nDiabetes Prediction (1) : "
                    "\nCVD Risk Classification Prediction (2) : "
                    "\nCVD 10-Year Risk Regression Prediction (3) : "
                    "\nPredict All Three (4) : "
                    "\nBack to Main Menu (5) : "
                ))

                if choice == 1:
                    self.user_input()

                    prediction_df = pd.DataFrame({
                        "Model": ["LightGBM", "XGBoost", "Random Forest"],
                        "Prediction": [
                            diabetes_labels[self.model_lightgbm_d.predict(self.new_data)[0]],
                            diabetes_labels[self.model_xg_d.predict(self.new_data)[0]],
                            diabetes_labels[self.model_random_d.predict(self.new_data)[0]]
                        ]
                    })

                elif choice == 2:
                    self.user_input()

                    prediction_df = pd.DataFrame({
                        "Model": ["LightGBM", "XGBoost", "Random Forest"],
                        "Prediction": [
                            cvd_labels[self.model_lightgbm_cvdc.predict(self.new_data)[0]],
                            cvd_labels[self.model_xg_cvdc.predict(self.new_data)[0]],
                            cvd_labels[self.model_random_cvdc.predict(self.new_data)[0]]
                        ]
                    })

                elif choice == 3:
                    self.user_input()

                    prediction_df = pd.DataFrame({
                        "Model": ["LightGBM", "XGBoost", "Random Forest"],
                        "Prediction": [
                            str(round(self.model_lightgbm_cvdr.predict(self.new_data)[0], 2)) + "%",
                            str(round(self.model_xg_cvdr.predict(self.new_data)[0], 2)) + "%",
                            str(round(self.model_random_cvdr.predict(self.new_data)[0], 2)) + "%"
                        ]
                    })

                elif choice == 4:
                    self.user_input()

                    prediction_df = pd.DataFrame({
                        "Target": [
                            "Diabetes",
                            "CVD Risk Category",
                            "CVD 10-Year Risk"
                        ],
                        "LightGBM": [
                            diabetes_labels[self.model_lightgbm_d.predict(self.new_data)[0]],
                            cvd_labels[self.model_lightgbm_cvdc.predict(self.new_data)[0]],
                            str(round(self.model_lightgbm_cvdr.predict(self.new_data)[0], 2)) + "%"
                        ],
                        "XGBoost": [
                            diabetes_labels[self.model_xg_d.predict(self.new_data)[0]],
                            cvd_labels[self.model_xg_cvdc.predict(self.new_data)[0]],
                            str(round(self.model_xg_cvdr.predict(self.new_data)[0], 2)) + "%"
                        ],
                        "Random Forest": [
                            diabetes_labels[self.model_random_d.predict(self.new_data)[0]],
                            cvd_labels[self.model_random_cvdc.predict(self.new_data)[0]],
                            str(round(self.model_random_cvdr.predict(self.new_data)[0], 2)) + "%"
                        ]
                    })

                elif choice == 5:
                    break

                else:
                    print("\n========== INVALID INPUT ==========")
                    print("Please enter a number between 1 and 5.")
                    continue

                # Display User Input
                input_df = self.new_data.T.reset_index()
                input_df.columns = ["Feature", "User Input"]

                print("\n========== USER INPUT ==========")
                print(input_df.to_string(index=False))

                # Display Prediction Results
                print("\n========== PREDICTION RESULTS ==========")
                print(prediction_df.to_string(index=False))

                if self.return_menu() == "no":
                    break

            except ValueError:
                print("\n========== INVALID INPUT ==========")
                print("That's not a number, try again.")



    def return_menu(self):
        choice = input("\nReturn to main menu? (yes/no): ").strip().lower()

        while choice not in ["yes", "no"]:
            print("Invalid input! Please enter yes or no.")
            choice = input("Return to main menu? (yes/no): ").strip().lower()

        if choice == "no":
            return choice

    def model_comparison(self):
        # Diabetes Classification
        self.model_lightgbm_d = joblib.load("lightgbm_diabetes.pkl")
        self.model_xg_d = joblib.load("xgboost_diabetes.pkl")
        self.model_random_d = joblib.load("random_forest_diabetes.pkl")

        # CVD Risk Classification
        self.model_lightgbm_cvdc = joblib.load("lightgbm_cvd_class.pkl")
        self.model_xg_cvdc = joblib.load("xgboost_cvd_class.pkl")
        self.model_random_cvdc = joblib.load("random_forest_cvd_class.pkl")

        # CVD Risk Regression
        self.model_lightgbm_cvdr = joblib.load("lightgbm_cvd_regression.pkl")
        self.model_xg_cvdr = joblib.load("xgboost_cvd_regression.pkl")
        self.model_random_cvdr = joblib.load("random_forest_cvd_regression.pkl")

        print("\n========== MODEL  RESULTS ==========")


        
    def menu(self,skip_ask=False):
        if skip_ask==True:
            choice="yes"
        else:
            choice = self.return_menu()
        if choice=="yes":
            while True:
                try:
                    choice = int(input("==========NCD Risk Prediction System=========="
                        "\nData Preprocessing (1) : "
                        "\nData Visualization (2) : "
                        "\nDiabetes Prediction Models (3) : "
                        "\nCVD Risk Classification Models (4) : "
                        "\nCVD Risk Regression Models (5) : "
                        "\nModel Performance Comparison (6) : "
                        "\nPrediction (7) : "
                        "\nExit (8) : "
                    ))
                    if choice==1:
                        self.data_preprocessign()
                    elif choice==2:
                        self.data_visualization()
                    elif choice==3:
                        self.model_diabetes()
                    elif choice==4:
                        self.model_cvd_class()
                    elif choice==5:
                        self.model_cvd_regression()
                    elif choice==7:
                        self.prediction()
                    elif choice==8:
                        break
                    else:
                        print("\n========== INVALID INPUT ==========")
                        print("Please enter a number between 1 and 8.")
                        continue

                    if self.return_menu() == "no":
                        break

                except ValueError:
                    print("\n========== INVALID INPUT ==========")
                    print("That's not a number, try again.")
           
            

   







obj=models(df,cleaned_df)
# obj.data_preprocessign()
# obj.model_diabetes()
# obj.model_cvd_class()
# obj.model_cvd_regression()
obj.menu(skip_ask=True)
# obj.user_input()

    
