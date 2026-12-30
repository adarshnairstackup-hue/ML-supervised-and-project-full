import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,ConfusionMatrixDisplay,classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


df=pd.read_csv("C:\Stackup\ML\logistic Regression\BInary\loan_approval_dataset.csv")
print(df)
X=df.drop(columns=["Applicant_ID","Loan_Status"])
Y=df["Loan_Status"].map({"Approved":1,"Rejected":0})
print("Features:")
print(X.head())
print("Target values (0 = Rejected, 1 = Approved):")
print(Y.head())
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
numerical_features=["Applicant_Income","Loan_Amount","Loan_Term_Months"]
categorical_features=["Employment_Status","Credit_History"]
preprocessor=ColumnTransformer(transformers=[("num",StandardScaler(),numerical_features),("cat",OneHotEncoder(handle_unknown="ignore"),categorical_features)])
model=Pipeline(steps=[("preprocessor",preprocessor),("classifier",LogisticRegression(max_iter=1000))])
model.fit(X_train,Y_train)
print("Model training completed.")
Y_pred=model.predict(X_test)
result=pd.DataFrame({"Actual":Y_test.map({0:"Rejected",1:"Approved"}).values,"Prediction":pd.Series(Y_pred).map({0: "Rejected", 1: "Approved"}).values})
print(result.head(10))
accuracy=accuracy_score(Y_test,Y_pred)
print(round(accuracy*100,2))
print("\\nClassification Report:")
print(classification_report(Y_test,Y_pred,target_names=["Rejected","Approved"],zero_division=0))
cm=confusion_matrix(Y_test,Y_pred)
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Approved","Rejected"]).plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()
new_applicant = pd.DataFrame([{
    "Applicant_Income": 75000,
    "Loan_Amount": 18000,
    "Credit_History": "Good",
    "Employment_Status": "Salaried",
    "Loan_Term_Months": 36
}])

prediction = model.predict(new_applicant)[0]
probabilities = model.predict_proba(new_applicant)[0]

status = "Approved" if prediction == 1 else "Rejected"
print("Predicted status:", status)
print(f"Estimated probability of approval: {probabilities[1]:.2%}")