import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split 
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
df=pd.read_csv(r"C:\Stackup\ML\naive bayes\spam.csv")
print(df)
df["label"]=df["v1"].replace({"ham":0,"spam":1}).astype(int)
print(df["label"].value_counts())
X=df["v2"]
Y=df["label"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
vectorizer = CountVectorizer(stop_words="english")

vectorizer = CountVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
# model = MultinomialNB()
# model.fit(X_train_vec, Y_train)
# y_pred = model.predict(X_test_vec)
# print("Accuracy:", accuracy_score(Y_test, y_pred))


model=Pipeline([("Vectorizer",vectorizer),("MultinomialNB",MultinomialNB())])
model.fit(X_train,Y_train)
ypred=model.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, ypred))
print(classification_report(Y_test, ypred, target_names=["Not Spam", "Spam"]))
ConfusionMatrixDisplay(confusion_matrix(Y_test, ypred),
                       display_labels=['ham', 'spam']).plot(cmap='Blues')
plt.show()
print(confusion_matrix(Y_test,ypred))

def predict_spam(text):
    result=model.predict([text])[0]
    return "Spam" if result == 1 else "Not Spam"

print(predict_spam("Congratulations! You won a free prize. Click now to claim"))
print(predict_spam("Hi, shall we meet tomorrow for the project discussion?"))