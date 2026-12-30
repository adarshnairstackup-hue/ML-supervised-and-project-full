import pandas as pd 
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix,ConfusionMatrixDisplay,roc_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.inspection import permutation_importance
df=pd.read_csv("C:\Stackup\ML\Random forrest\heart_disease.csv")
print(df)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
df["ca"] = df["ca"].str.strip().replace("?", np.nan).astype(float)
df["thal"] = df["thal"].str.strip().replace("?", np.nan).astype(float)
df["ca"] = df["ca"].fillna(df["ca"].median())
df["thal"] = df["thal"].fillna(df["thal"].median())
df["label"]=df["num"].replace([1,2,3,4],1)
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
X=df.drop(columns=["num","label"])
Y=df["label"]
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, stratify = Y, random_state = 42)
model=Pipeline([("Scaler",StandardScaler()),("SVC",SVC(kernel="rbf",probability=True))]).fit(X_train,y_train)
ypred=model.predict(X_test)
print("accuracy",accuracy_score(y_test,ypred))
result = classification_report(y_test, ypred)
print(result)
cm = confusion_matrix(y_test, ypred)
disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = ["No Disease", "Disease"])
disp.plot(cmap = "Blues")
plt.show()
maxscore=0
for cv in [3,5,7,10]:
    score=cross_val_score(model,X,Y,cv=cv).mean()
    if score > maxscore:
        maxscore=score
        best_cv=cv
print("Best CV =",best_cv)
print("Best Score =",maxscore)

prob = model.predict_proba(X_test)[:,1]

fpr,tpr,threshold = roc_curve(y_test,prob)

plt.plot(fpr,tpr,label="AUC = "+str(roc_auc_score(y_test,prob)))
plt.plot([0,1],[0,1],linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
imp=permutation_importance(model,X_test,y_test,n_repeats=10,random_state=42)
importance=pd.Series(imp.importances_mean,index=X.columns).sort_values()
importance.plot(kind="barh")
plt.title("Feature Importance")
plt.show()
    