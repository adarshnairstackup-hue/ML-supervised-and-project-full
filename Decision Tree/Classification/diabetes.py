import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay,confusion_matrix,accuracy_score,classification_report
from sklearn.tree import DecisionTreeClassifier,plot_tree

df=pd.read_csv("C:\Stackup\ML\Decision Tree\Classification\diabetes.csv")
print(df)
features=["Glucose","Age","BMI","BloodPressure"]
df=df[features+["Outcome"]]
for col in ["Glucose","BMI","BloodPressure",]:
    df[col]=df[col].replace(0,df[col].median())
print(df.isnull().sum())
print(df["Outcome"].value_counts())
df["Outcome"].value_counts().sort_index().plot(kind="bar")
plt.xticks([0,1],["Diabetic","Non Diabetic"],rotation=0)
plt.title('Class distribution')
# plt.show()
X=df[features]
Y=df["Outcome"]

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
model=DecisionTreeClassifier(max_depth=4,random_state=42)
model.fit(X_train,Y_train)
y_pred=model.predict(X_test)
accuracy=accuracy_score(Y_test,y_pred)
print(accuracy)
cm=confusion_matrix(Y_test,y_pred)
print(classification_report(Y_test,y_pred,target_names=["Diabetic","Non Diabetic"]))
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Diabetic","Non Diabetic"]).plot(cmap="Blues")
# plt.show()
plt.figure(figsize=(16,8))
plot_tree(model,feature_names=features,class_names=["Diabetic","Non Diabetic"],filled=True,rounded=True,fontsize=14)
# plt.show()
imp=pd.Series(model.feature_importances_,index=features).sort_values()
imp.plot(kind="barh")
plt.title('Feature importance')
# plt.show()
for d in range(1,11):
    m=DecisionTreeClassifier(max_depth=d,random_state=42).fit(X_train,Y_train)
    print("D=",d,"Train=",round(m.score(X_train,Y_train),2),"Test=",round(m.score(X_test,Y_test),2))
new_patient = pd.DataFrame([[50, 13.0, 34, 180]], columns=features)  # Glucose, BMI, Age, BloodPressure
result = model.predict(new_patient)[0]
print('Diabetic' if result == 1 else 'Non-diabetic')

