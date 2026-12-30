import pandas as pd 
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix,ConfusionMatrixDisplay,roc_curve, roc_auc_score
df=pd.read_csv("C:\Stackup\ML\Random forrest\heart_disease.csv")
print(df)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
df["ca"] = df["ca"].str.strip().replace("?", np.nan).astype(float)
df["thal"] = df["thal"].str.strip().replace("?", np.nan).astype(float)
df["ca"] = df["ca"].fillna(df["ca"].median())
df["thal"] = df["thal"].fillna(df["thal"].median())
print(df.info())
sns.heatmap(df.corr(),annot=True,cmap="Blues")
plt.tight_layout()
plt.show()
sns.countplot(data=df,x="num")
plt.title("Heart Disease Distribution")
plt.show()
sns.boxplot(data=df[["age","trestbps","chol","thalach","oldpeak"]])
plt.title("Numerical Features Distribution")
plt.show()
X=df.drop(columns=["num"])
Y=df["num"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
model=RandomForestClassifier(n_estimators=100,random_state=42,class_weight="balanced")
model.fit(X_train,Y_train)
ypred=model.predict(X_test)
print("accuracy",accuracy_score(Y_test,ypred))
print(classification_report(Y_test,ypred))
ConfusionMatrixDisplay(confusion_matrix(Y_test, ypred),
                       display_labels=['0', '1','2','3','4']).plot(cmap='Blues')
plt.show()
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
imp.plot(kind='barh')
plt.title('Feature importance')
plt.show()
# new_data = pd.DataFrame([
#     [45, 1, 3, 130, 230, 0, 0, 175, 0, 0.5, 1, 0, 3],
#     [58, 1, 4, 150, 270, 0, 2, 125, 1, 2.0, 2, 2, 7],
#     [62, 0, 4, 145, 260, 1, 2, 115, 1, 3.0, 3, 2, 6],
#     [55, 1, 2, 140, 240, 0, 1, 130, 1, 2.5, 2, 3, 7]
# ], columns=X.columns)

# new_pred = model.predict(new_data)

# levels = {
#     0: "No Heart Disease",
#     1: "Heart Disease - Category 1",
#     2: "Heart Disease - Category 2",
#     3: "Heart Disease - Category 3",
#     4: "Heart Disease - Category 4"
# }

# for i in range(len(new_pred)):
#     print("Patient", i+1, ":", levels[new_pred[i]])
plt.figure(figsize=(7,5))
plt.scatter(Y_test,ypred,alpha=0.6)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()
df["result"]=df["num"].replace([1,2,3,4],1)
y2=df["result"]
X_train,X_test,Y_train,Y_test=train_test_split(X,y2,test_size=0.2,random_state=42,stratify=Y)
model2=RandomForestClassifier(n_estimators=100,random_state=42)
model2.fit(X_train,Y_train)
ypred=model2.predict(X_test)
print("accuracy",accuracy_score(Y_test,ypred))
print(classification_report(Y_test,ypred))
ConfusionMatrixDisplay(confusion_matrix(Y_test, ypred),
                       display_labels=['0', '1']).plot(cmap='Blues')
plt.show()
imp = pd.Series(model2.feature_importances_, index=X.columns).sort_values()
imp.plot(kind='barh')
plt.title('Feature importance')
plt.show()

prob = model2.predict_proba(X_test)[:,1]

fpr,tpr,threshold = roc_curve(Y_test,prob)

plt.plot(fpr,tpr,label="AUC = "+str(roc_auc_score(Y_test,prob)))
plt.plot([0,1],[0,1],linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
new_data = pd.DataFrame([
    [45, 1, 3, 130, 230, 0, 0, 175, 0, 0.5, 1, 0, 3],
    [58, 1, 4, 150, 270, 0, 2, 125, 1, 2.0, 2, 2, 7],
    [62, 0, 4, 145, 260, 1, 2, 115, 1, 3.0, 3, 2, 6],
    [55, 1, 2, 140, 240, 0, 1, 130, 1, 2.5, 2, 3, 7]
], columns=X.columns)

new_pred = model2.predict(new_data)

levels = {
    0: "No Heart Disease",
    1: "Heart Disease - Category 1"
}

for i in range(len(new_pred)):
    print("Patient", i+1, ":", levels[new_pred[i]])