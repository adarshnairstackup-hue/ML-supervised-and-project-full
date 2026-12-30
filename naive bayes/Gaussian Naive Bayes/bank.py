import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split 
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
df=pd.read_csv(r"C:\Stackup\ML\naive bayes\Gaussian Naive Bayes\banknote_authentication.csv")
print(df)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
df=df.drop_duplicates()
print(df.duplicated().sum())
sns.countplot(data=df,x=df["class"])
plt.show()
sns.heatmap(df.corr(),annot=True,cmap="Blues")
plt.show()
X=df.drop(columns=["class"])
Y=df["class"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
model=GaussianNB().fit(X_train,Y_train)
ypred=model.predict(X_test)
print("Accuracy",accuracy_score(Y_test,ypred))