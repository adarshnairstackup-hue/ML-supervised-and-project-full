import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix,ConfusionMatrixDisplay,roc_curve, roc_auc_score,precision_recall_curve,auc
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

df=pd.read_csv(r"C:\Stackup\ML\svm\credit card\card_transdata.csv\card_transdata.csv")
print(df)
print(df.isnull().sum())
print(df.duplicated().sum())

df["label"]=df["fraud"].map({0:"Real",1:"Fraud"})
sns.countplot(data=df,x="label")
plt.show()
# plt.figure(figsize=(12,9))
# sns.heatmap(df.drop(columns=["label"]).corr(),annot=True,cmap="Blues",fmt=".2f")
# plt.show()
X=df.drop(columns=["label","fraud"])
Y=df["fraud"]
X_train,X_test,Y_train,Y_test=train_test_split(
    X,Y,test_size=0.2,random_state=42,stratify=Y
)
model=Pipeline([("Scaler",StandardScaler()),("Svm",LinearSVC(class_weight="balanced",max_iter=5000))]).fit(X_train,Y_train)
ypred=model.predict(X_test)
accuracy=accuracy_score(Y_test,ypred)
print(round(accuracy*100,2),"%")
print(classification_report(Y_test,ypred))
print(confusion_matrix(Y_test,ypred))
ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(Y_test,ypred),display_labels=["Real","Fraud"]).plot(cmap="Blues")
plt.show()
score=model.decision_function(X_test)
fpr,tpr,treshold=roc_curve(Y_test,score)
roc_auc=auc(fpr,tpr)

plt.plot(fpr,tpr,label="AUC = "+str(round(roc_auc,3)))
plt.plot([0,1],[0,1],"--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

precision,recall,threshold=precision_recall_curve(Y_test,score)

plt.plot(recall,precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()

importance=pd.DataFrame({
    "Feature":X.columns,
    "Coefficient":model.named_steps["Svm"].coef_[0]
})

importance["Importance"]=importance["Coefficient"].abs()
importance=importance.sort_values(by="Importance",ascending=False)

print(importance)

sns.barplot(data=importance,x="Importance",y="Feature")
plt.title("SVM Feature Importance")
plt.show()
