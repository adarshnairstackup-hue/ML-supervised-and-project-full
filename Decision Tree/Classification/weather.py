import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay,confusion_matrix,accuracy_score,classification_report
from sklearn.tree import DecisionTreeClassifier,plot_tree
df=pd.read_csv("C:\Stackup\ML\Decision Tree\Classification\weather_data.csv")
print(df)
print(df.isnull().sum())
print(df.dtypes)
df["humidity"]=df["humidity"].fillna(df["humidity"].median())
df["temperature"]=df["temperature"].fillna(df["temperature"].median())
print(df.isnull().sum())
