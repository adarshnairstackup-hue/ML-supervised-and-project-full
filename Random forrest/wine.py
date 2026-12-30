import pandas as pd 
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error,roc_curve, roc_auc_score,root_mean_squared_error
df=pd.read_csv(r"C:\Stackup\ML\Random forrest\Wine dataset.csv")
print(df)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
plt.Figure(figsize=(16,10))
sns.heatmap(df.corr(),annot=True,cmap="coolwarm")
# plt.tight_layout()
# plt.show()
fig,axs=plt.subplots(2,3,figsize=(15,8))

axs[0,0].hist(df["Alcohol"],bins=15,edgecolor="black")
axs[0,0].set_xlabel("Alcohol")
axs[0,0].set_ylabel("Frequency")
axs[0,0].set_title("Alcohol Distribution")

axs[0,1].scatter(df["Proline "],df["Alcohol"])
axs[0,1].set_xlabel("Proline")
axs[0,1].set_ylabel("Alcohol")
axs[0,1].set_title("Proline vs Alcohol")

axs[0,2].scatter(df["Color intensity"],df["Alcohol"])
axs[0,2].set_xlabel("Color Intensity")
axs[0,2].set_ylabel("Alcohol")
axs[0,2].set_title("Color Intensity vs Alcohol")

axs[1,0].boxplot(df["Alcohol"])
axs[1,0].set_ylabel("Alcohol")
axs[1,0].set_title("Alcohol Outliers")

axs[1,1].scatter(df["Total phenols"],df["Alcohol"])
axs[1,1].set_xlabel("Total Phenols")
axs[1,1].set_ylabel("Alcohol")
axs[1,1].set_title("Total Phenols vs Alcohol")

axs[1,2].scatter(df["Alcalinity of ash"],df["Alcohol"])
axs[1,2].set_xlabel("Alcalinity of Ash")
axs[1,2].set_ylabel("Alcohol")
axs[1,2].set_title("Alcalinity of Ash vs Alcohol")

plt.tight_layout()
plt.show()

X = df.drop(columns=["Alcohol", "class"])
Y = df["Alcohol"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
model=RandomForestRegressor(n_estimators=100,random_state=42)
model.fit(X_train,Y_train)
ypred=model.predict(X_test)
print("R2 Score:", r2_score(Y_test, ypred))
print("MAE:", mean_absolute_error(Y_test, ypred))
print("MSE:", mean_squared_error(Y_test, ypred))
print("RMSE:", root_mean_squared_error(Y_test, ypred))

plt.Figure(figsize=(6,6))
plt.scatter(Y_test,ypred)
plt.plot([Y_test.min(),Y_test.max()],[Y_test.min(),Y_test.max()],color="red",linestyle="--") 
plt.xlabel(" Actual Alcohol")
plt.ylabel("Predicted Alcohol")
plt.title("Actual vs Predicted ")
plt.grid(axis="both")
plt.show()
residuals = Y_test - ypred
plt.scatter(ypred,residuals)
plt.axhline(y=0,color="red",linestyle="--")
plt.xlabel("Predicted Alcohol")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()
new_data = pd.DataFrame([
    [3.10,2.56,15.2,116,2.70,3.03,0.17,1.66,5.10,0.96,3.36,845],
    [4.04,2.44,18.9,111,2.85,2.65,0.30,1.25,5.24,0.87,3.33,1080],
    [1.92,2.72,20.0,120,2.80,3.14,0.33,1.97,6.20,1.07,2.65,1280],
    [3.43,2.00,19.0,87,2.00,1.64,0.37,1.87,1.28,0.93,3.05,564],
    [1.35,2.70,20.0,94,2.74,2.92,0.29,2.49,2.65,0.96,3.26,680],
    [2.56,2.35,20.0,89,1.40,0.50,0.37,0.64,5.60,0.70,2.47,780],
    [1.81,2.61,20.0,96,2.53,2.61,0.28,1.66,3.52,1.12,3.82,845],
    [3.12,2.62,24.0,123,1.40,1.57,0.22,1.25,8.60,0.59,1.30,500]
], columns=X.columns)
ypred = model.predict(new_data)

actual = [13.64,14.21,14.30,12.00,11.61,13.36,13.50,13.50]

for i in range(len(ypred)):
    print("Sample",i+1,"Actual:",actual[i],"Predicted:",ypred[i])






#classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.model_selection import cross_val_score

df=pd.read_csv(r"C:\Stackup\ML\Random forrest\Wine dataset.csv")
print(df)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
sns.countplot(data=df,x=df["class"])
plt.show()
X=df.drop(columns=["class"])
Y=df["class"]

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)

model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train,Y_train)

ypred=model.predict(X_test)

print("Accuracy:",accuracy_score(Y_test,ypred))
print("Confusion Matrix:\n",confusion_matrix(Y_test,ypred))
print("Classification Report:\n",classification_report(Y_test,ypred))

plt.figure(figsize=(6,6))
sns.heatmap(confusion_matrix(Y_test,ypred),annot=True,fmt="d",cmap="Blues")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix")
plt.show()

new_data=pd.DataFrame([
    [3.10,2.56,15.2,116,2.70,3.03,0.17,1.66,5.10,0.96,3.36,845],
    [4.04,2.44,18.9,111,2.85,2.65,0.30,1.25,5.24,0.87,3.33,1080],
    [1.92,2.72,20.0,120,2.80,3.14,0.33,1.97,6.20,1.07,2.65,1280],
    [3.43,2.00,19.0,87,2.00,1.64,0.37,1.87,1.28,0.93,3.05,564],
    [1.35,2.70,20.0,94,2.74,2.92,0.29,2.49,2.65,0.96,3.26,680],
    [2.56,2.35,20.0,89,1.40,0.50,0.37,0.64,5.60,0.70,2.47,780],
    [1.81,2.61,20.0,96,2.53,2.61,0.28,1.66,3.52,1.12,3.82,845],
    [3.12,2.62,24.0,123,1.40,1.57,0.22,1.25,8.60,0.59,1.30,500]
],columns=[col for col in X.columns if col!="Alcohol"])

actual=[13.64,14.21,14.30,12.00,11.61,13.36,13.50,13.50]

new_data["Alcohol"]=actual
new_data=new_data[X.columns]



ypred=model.predict(new_data)

for i in range(len(ypred)):
    print("Sample",i+1,"Predicted:",ypred[i])

for n in [50,100,150,200,300,500]:
    model=RandomForestClassifier(n_estimators=n,random_state=42)
    model.fit(X_train,Y_train)
    ypred=model.predict(X_test)
    print("Trees:",n,"Accuracy:",accuracy_score(Y_test,ypred))
    
    
scores=cross_val_score(model,X,Y,cv=5)

print("Scores:",scores)
print("Mean:",scores.mean())
print("Standard Deviation:",scores.std())