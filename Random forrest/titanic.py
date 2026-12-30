import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
df=pd.read_csv(r"C:\Stackup\ML\Random forrest\titanic.csv")
print(df)
print(df.isnull().sum())
df["Age"]=df["Age"].fillna(df["Age"].median())
print(df.isnull().sum())
df["Sex"]=df["Sex"].replace({"male":1,"female":0})
sns.countplot(data=df,x=df["Survived"])
plt.show()
sns.heatmap(df.drop(columns=["Cabin","PassengerId","Name","Ticket","Embarked"]).corr(),annot=True,cmap="Blues")
plt.show()
sns.countplot(data=df,x="Sex",hue="Survived")
plt.title("Survival Based on Gender")
plt.xlabel("Gender (0 = Female, 1 = Male)")
plt.ylabel("Number of Passengers")
plt.show()
sns.countplot(data=df,x="Pclass",hue="Survived")
plt.title("Survival Based on Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.show()
sns.histplot(data=df,x="Age",hue="Survived",bins=20,kde=True)
plt.title("Age Distribution Based on Survival")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.show()

X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)

y_pred = rf_classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", classification_rep)

sample = X_test.iloc[0:1]
prediction = rf_classifier.predict(sample)

sample_dict = sample.iloc[0].to_dict()
print(f"\nSample Passenger: {sample_dict}")
print(f"Predicted Survival: {'Survived' if prediction[0] == 1 else 'Did Not Survive'}")

