import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix,ConfusionMatrixDisplay,roc_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer


df=pd.read_csv(r"C:\Stackup\ML\svm\fake real news\fake_real_news_combined.csv")
print(df)
print(df.isnull().sum())
print(df.duplicated().sum())
df=df.drop_duplicates()
print(df.duplicated().sum())
print(df.info())
print(df["label"].value_counts())
message_length=df["text"].str.len()
word_count=df["text"].str.split().str.len()
df["message_length"]=message_length
df["news_type"]=df["label"].map({0:"Fake",1:"Real"})

# fig,axes=plt.subplots(1,3,figsize=(18,5))

# sns.countplot(data=df,x="news_type",ax=axes[0])
# axes[0].set_title("Fake vs Real News Distribution")
# axes[0].set_xlabel("News Type")
# axes[0].set_ylabel("Number of Articles")

# sns.histplot(x=message_length,hue=df["news_type"],bins=30,ax=axes[1])
# axes[1].set_title("Article Length Distribution")
# axes[1].set_xlabel("Article Length (Characters)")
# axes[1].set_ylabel("Number of Articles")

# sns.histplot(x=word_count,hue=df["news_type"],bins=30,ax=axes[2])
# axes[2].set_title("Word Count Distribution")
# axes[2].set_xlabel("Number of Words")
# axes[2].set_ylabel("Number of Articles")

# plt.tight_layout()
# plt.show()
real=df[df["news_type"]=="Real"]["text"]
fake=df[df["news_type"]=="Fake"]["text"]
vectorizer_real=CountVectorizer(stop_words="english")
vectorizer_fake=CountVectorizer(stop_words="english")
Real_words=vectorizer_real.fit_transform(real)
Fake_words=vectorizer_fake.fit_transform(fake)
real_count=Real_words.sum(axis=0).A1
fake_count=Fake_words.sum(axis=0).A1
real_names=vectorizer_real.get_feature_names_out()
fake_names=vectorizer_fake.get_feature_names_out()
real_df=pd.DataFrame({"word":real_names,"count":real_count})
fake_df=pd.DataFrame({"word":fake_names,"count":fake_count})
print(real_df.sort_values(by="count",ascending=False).head(10))
print(fake_df.sort_values(by="count",ascending=False).head(10))
# fig,axes=plt.subplots(1,2,figsize=(14,5))

# sns.barplot(data=real_df.sort_values(by="count",ascending=False).head(10),
#             x="count",y="word",ax=axes[0])
# axes[0].set_title("Top 10 Words in Real News")
# axes[0].set_xlabel("Word Frequency")
# axes[0].set_ylabel("Words")

# sns.barplot(data=fake_df.sort_values(by="count",ascending=False).head(10),
#             x="count",y="word",ax=axes[1])
# axes[1].set_title("Top 10 Words in Fake News")
# axes[1].set_xlabel("Word Frequency")
# axes[1].set_ylabel("Words")

# plt.tight_layout()
# plt.show()
X=df["text"]
Y=df["label"]
X_train,X_test,Y_train,Y_test=train_test_split(
    X,Y,test_size=0.2,random_state=42,stratify=Y
)
model=Pipeline([
    ("Vectorizer",TfidfVectorizer(stop_words="english")),
    ("SVM",SVC(kernel="linear"))
]).fit(X_train,Y_train)
ypred=model.predict(X_test)
accuracy=accuracy_score(Y_test,ypred)
print(round(accuracy*100,2),"%")