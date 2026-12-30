import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,cross_val_predict,cross_val_score
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

df=pd.read_csv("C:\Stackup\ML\KNN\iris.csv")
print(df)
# sns.pairplot(df.drop(columns="target"),hue="target_name")
# plt.show()
X=df.drop(columns=["target","target_name"])
Y=df["target"]
names=df.drop_duplicates("target").sort_values("target")["target_name"].tolist()
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
scaler=StandardScaler()
X_trains=scaler.fit_transform(X_train)
X_tests=scaler.transform(X_test)
best_score = 0
for cv in [3,5,7,10]:
    for k in range(1,26):
        score = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_trains, Y_train, cv=cv).mean()

        if score > best_score:
            best_score = score
            best_k = k
            best_cv = cv

print("Best Neighbors =",best_k)
print("Best CV =",best_cv)
print("Best Score =",best_score)
ks = range(1, 26)
cv_scores = [cross_val_score(KNeighborsClassifier(n_neighbors=k), X_trains, Y_train, cv=best_cv).mean() for k in ks]
plt.plot(ks, cv_scores, marker="o")
plt.xlabel("k"); plt.ylabel("CV accuracy"); plt.title("Choosing k"); plt.grid(True)
plt.show()

knn=KNeighborsClassifier(n_neighbors=10).fit(X_trains,Y_train)
Ypred=knn.predict(X_tests)
print("Test accuracy:", round(accuracy_score(Y_test, Ypred), 4))
print(classification_report(Y_test, Ypred, target_names=names))
sns.heatmap(confusion_matrix(Y_test,Ypred),annot=True,cmap="Blues",xticklabels=names, yticklabels=names)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.show()

sample = pd.DataFrame([[6.3,2.7,4.9,1.8
]], columns=X.columns)
pred = knn.predict(scaler.transform(sample))[0]
print("Predicted species:", names[pred])

