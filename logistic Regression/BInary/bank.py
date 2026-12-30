import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,ConfusionMatrixDisplay,classification_report
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline

df=pd.read_csv(r"C:\Stackup\ML\logistic Regression\BInary\bank-full.csv",sep=";")
print(df)
print(df.isnull().sum())
print(df.dtypes)
print(df.duplicated().sum())
sns.countplot(data=df,x="y")
plt.title("Subscription for bank term deposit")
# plt.show()
X=df.drop(columns=["y","duration"])
Y=df["y"].map({"no":1,"yes":0})
print(X.head())
print(Y.head())
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
numerical=["age","balance","day","campaign","pdays","previous"]
cat=["job","marital","education","default","housing","loan","contact","month","poutcome"]
processor=ColumnTransformer(transformers=[("num",StandardScaler(),numerical),("cat",OneHotEncoder(),cat)])
model=Pipeline(steps=[("preprocessor",processor),("Classifier",LogisticRegression(max_iter=1000,class_weight="balanced"))])
model.fit(X_train,Y_train)
y_pred=model.predict(X_test)
results=pd.DataFrame({"Actual":Y_test.map({1:"No",0:"Yes"}).values,"Predicted":pd.Series(y_pred).map({1:"No",0:"Yes"}).values})
print(results.head())
accuracy=accuracy_score(Y_test,y_pred)
print(round(accuracy*100,2))
cr=classification_report(Y_test,y_pred,target_names=["no","yes"],zero_division=0)
print(cr)
cm=confusion_matrix(Y_test,y_pred,labels=[1,0])
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["no","yes"]).plot(cmap="Blues")
probabilities=model.predict_proba(X_test)[0]
print(probabilities[1])
# plt.show()
new_applicant = pd.DataFrame([{
    "age": 35,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "balance": 5000,
    "housing": "no",
    "loan": "no",
    "contact": "cellular",
    "day": 15,
    "month": "may",
    "campaign": 1,
    "pdays": 10,
    "previous": 2,
    "poutcome": "success"
}])

prediction = model.predict(new_applicant)[0]
probabilities = model.predict_proba(new_applicant)[0]

status = "Subscribed" if prediction == 0 else "Not Subscribed"
print("Predicted status:", status)
print(f"Estimated probability of subscription: {probabilities[0]:.2%}")

new_applicant = pd.DataFrame([{
    "age": 25,
    "job": "blue-collar",
    "marital": "single",
    "education": "primary",
    "default": "yes",
    "balance": -500,
    "housing": "yes",
    "loan": "yes",
    "contact": "unknown",
    "day": 20,
    "month": "nov",
    "campaign": 5,
    "pdays": 999,
    "previous": 0,
    "poutcome": "failure"
}])

prediction = model.predict(new_applicant)[0]
probabilities = model.predict_proba(new_applicant)[0]

status = "Subscribed" if prediction == 0 else "Not Subscribed"
print("Predicted status:", status)
print(f"Estimated probability of subscription: {probabilities[0]:.2%}")