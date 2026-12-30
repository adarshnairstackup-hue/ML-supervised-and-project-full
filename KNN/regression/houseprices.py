import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
df=pd.read_csv(r"C:\Stackup\ML\KNN\regression\house prices.csv")
print(df)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
plt.figure(figsize=(12,8))
sns.heatmap(df.drop(columns=["X1 transaction date"]).corr(),annot=True,cmap="Blues")
plt.tight_layout()
plt.show()

df["price_range"]=pd.cut(
    df["Y house price of unit area"],
    bins=[
        df["Y house price of unit area"].min(),
        df["Y house price of unit area"].quantile(0.33),
        df["Y house price of unit area"].quantile(0.66),
        df["Y house price of unit area"].max()
    ],
    labels=["Low","Medium","High"],
    include_lowest=True
)
df["age_range"]=pd.cut(
    df["X2 house age"],
    bins=[
        df["X2 house age"].min(),
        df["X2 house age"].quantile(0.33),
        df["X2 house age"].quantile(0.66),
        df["X2 house age"].max()
    ],
    labels=["New","Moderate","Old"],
    include_lowest=True
)
# sns.boxplot(data=df,x="price_range",y="X3 distance to the nearest MRT station")
# plt.show()
# sns.countplot(data=df,x="price_range")
# plt.show()
# sns.scatterplot(
#     data=df,
#     x="X3 distance to the nearest MRT station",
#     y="Y house price of unit area"
# )
# plt.title("House Price vs Distance to MRT Station")
# plt.xlabel("Distance to Nearest MRT Station")
# plt.ylabel("House Price per Unit Area")
# plt.show()
# sns.scatterplot(
#     data=df,
#     x="X2 house age",
#     y="Y house price of unit area"
# )
# plt.title("House Price vs House Age")
# plt.xlabel("House Age (Years)")
# plt.ylabel("House Price per Unit Area")
# plt.show()
# sns.boxplot(
#     data=df,
#     x="X4 number of convenience stores",
#     y="Y house price of unit area"
# )
# sns.boxplot(
#     data=df,
#     x="price_range",
#     y="X4 number of convenience stores"
# )
# plt.title("Convenience Stores vs House Price Range")
# plt.xlabel("House Price Range")
# plt.ylabel("Number of Convenience Stores")
# plt.show()
# sns.histplot(data=df,x="Y house price of unit area",bins=20,kde=True)
# plt.title("Distribution of House Prices")
# plt.xlabel("House Price per Unit Area")
# plt.ylabel("Frequency")
# plt.show()
# sns.countplot(data=df,x="age_range")
# plt.title("Distribution of House Age Groups")
# plt.xlabel("House Age Group")
# plt.ylabel("Number of Houses")
# plt.show()
print(df)
X=df.drop(columns=["X1 transaction date","Y house price of unit area","price_range","age_range"])
Y=df["Y house price of unit area"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
maxscore=0
cvs=[3,5,7,10]
for cv in cvs:
    for k in range(1,30):
        model=Pipeline([("scaler",StandardScaler()),("knn",KNeighborsRegressor(n_neighbors=k))])
        score=cross_val_score(model,X_train,Y_train,cv=cv).mean()
        if score>maxscore:
            maxscore = score
            best_score = score
            best_k = k
            best_cv = cv
            
print("Best Neighbors =",best_k)
print("Best CV =",best_cv)
print("Best Score =",best_score)
ks=range(1,30)
ks = range(1,30)
cv_scores = [
    cross_val_score(
        Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=k))
        ]),
        X_train, Y_train, cv=best_cv
    ).mean()
    for k in ks
]
plt.plot(ks, cv_scores, marker="o")
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("CV R2 Score")
plt.title("Choosing Best k")
plt.grid(True)
plt.show()
best_model=Pipeline([
    ("scaler",StandardScaler()),
    ("knn",KNeighborsRegressor(n_neighbors=best_k))
])
best_model.fit(X_train,Y_train)
ypred=best_model.predict(X_test)
print("R2 Score =",r2_score(Y_test,ypred))
print("MAE =",mean_absolute_error(Y_test,ypred))
print("MSE =",mean_squared_error(Y_test,ypred))
print("RMSE =",np.sqrt(mean_squared_error(Y_test,ypred)))
plt.scatter(Y_test,ypred)
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Car Prices")
plt.ticklabel_format(style="plain")
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.tight_layout()
plt.show()
plt.Figure(figsize=(6,6))
plt.scatter(Y_test,ypred)
plt.plot([Y_test.min(),Y_test.max()],[Y_test.min(),Y_test.max()],color="red",linestyle="--") #doubt
plt.xlabel(" Actual Price (₹)")
plt.ylabel("Predicted Price (₹)")
plt.title("Actual vs Predicted Car Price")
plt.grid(axis="both")
plt.show()
residuals = Y_test - ypred

plt.scatter(ypred,residuals)
plt.axhline(y=0,color="red",linestyle="--")
plt.xlabel("Predicted House Price")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid(True)
plt.show()

result = permutation_importance(best_model,X_test,Y_test,n_repeats=10,random_state=42)

imp = pd.Series(result.importances_mean,index=X_test.columns).sort_values()

imp.plot(kind="barh",figsize=(10,6))
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

new_data = pd.DataFrame({
    "X2 house age": [5, 15, 30],
    "X3 distance to the nearest MRT station": [300, 1500, 4000],
    "X4 number of convenience stores": [8, 5, 1],
    "X5 latitude": [24.98, 24.96, 24.95],
    "X6 longitude": [121.54, 121.53, 121.50]
})

new_predictions = best_model.predict(new_data)

for i in range(len(new_data)):
    print("House",i+1,"Predicted Price =",new_predictions[i])