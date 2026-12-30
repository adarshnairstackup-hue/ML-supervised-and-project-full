import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay,classification_report,accuracy_score,auc,RocCurveDisplay,roc_curve,precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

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
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
# maxaccuracy=0
# for d in range (1,24,1):
#     model=XGBClassifier( n_estimators=100,
#                             max_depth=d,
#                             learning_rate=0.1,
#                             random_state=42).fit(X_train,Y_train)
#     ypred=model.predict(X_test)
#     accuracy=accuracy_score(Y_test,ypred)
#     if accuracy>maxaccuracy:
#         maxaccuracy=accuracy
#         bestd=d
#         bestmodel=model
# print("Best Accuracy:",maxaccuracy)
# print("Best Depth:",bestd)
model=XGBClassifier( n_estimators=100,
                            max_depth=7,
                            learning_rate=0.1,
                            random_state=42).fit(X_train,Y_train)
ypred=model.predict(X_test)
print(classification_report(Y_test,ypred))
cm=confusion_matrix(Y_test,ypred)
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Real","fraud"]).plot(cmap="Blues")
plt.show()
scores=model.predict_proba(X_test)[:,1]
fpr,tpr,treshold=roc_curve(Y_test,scores)
roc_auc=auc(fpr,tpr)

plt.plot(fpr,tpr,label="AUC = "+str(round(roc_auc,3)))
plt.plot([0,1],[0,1],"--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

precision,recall,threshold=precision_recall_curve(Y_test,scores)

plt.plot(recall,precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()
