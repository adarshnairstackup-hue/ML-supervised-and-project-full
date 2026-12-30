import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.tree import DecisionTreeRegressor,plot_tree
from sklearn.metrics import confusion_matrix, r2_score,precision_score,ConfusionMatrixDisplay,classification_report,mean_squared_error,mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline

df=pd.read_csv("C:\Stackup\ML\Decision Tree\Regressor\Car details v3.csv")
print(df)
print(df.shape)
print(df.isnull().sum())
print(df.dtypes)
df["mileage"]=df["mileage"].str.replace("kmpl","",regex=False).str.replace(" km/kg", "", regex=False)
df["mileage"]=df["mileage"].astype(float)
df["mileage"].fillna(df["mileage"].median())
df["engine"]=df["engine"].str.replace("cc","",regex=False).str.replace("CC","",regex=False)
df["engine"]=df["engine"].astype(float)
df["engine"].fillna(df["engine"].median())
df["max_power"] = df["max_power"].str.replace("bhp","", regex=False)
df["max_power"] = df["max_power"].str.strip()
df["max_power"] = df["max_power"].replace("", np.nan)
df["max_power"] = df["max_power"].astype(float)
df["max_power"].fillna(df["max_power"].median())
df["torque"] = df["torque"].str.extract(r"([\d.]+)").astype(float)
print(df)
print(df.isnull().sum())
print(df.dtypes)
print(df.duplicated().sum())
df=df.drop_duplicates()
print(df.duplicated().sum())
# sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm")
# plt.tight_layout()
# plt.show()
# sns.barplot(data=df, x="fuel", y="selling_price")
# plt.show()
X=df.drop(columns=["selling_price","name"])
Y=df["selling_price"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
numerical=["year","km_driven","mileage","engine","max_power","torque","seats"]
cat=["fuel","seller_type","transmission","owner"]
processor=ColumnTransformer(transformers=[("num",StandardScaler(),numerical),("cat",OneHotEncoder(handle_unknown="ignore"),cat)])
for d in range(1, 21):
    m = Pipeline(steps=[
        ("processor",processor),
        ("regressor",DecisionTreeRegressor(max_depth=d,random_state=42))
    ]).fit(X_train,Y_train)

    print(f'depth={d:2d}  train={m.score(X_train,Y_train):.3f}  test={m.score(X_test,Y_test):.3f}')
model=Pipeline(steps=[("preprocessors",processor),("regressor",DecisionTreeRegressor(max_depth=12,random_state=42))])
model.fit(X_train,Y_train)

y_pred=model.predict(X_test)
print("R2 score",r2_score(Y_test,y_pred))
print("Mse",mean_squared_error(Y_test,y_pred))
print("MAE",mean_absolute_error(Y_test,y_pred))
# plt.scatter(Y_test,y_pred)
# plt.xlabel("Actual Selling Price")
# plt.ylabel("Predicted Selling Price")
# plt.title("Actual vs Predicted Car Prices")
# plt.ticklabel_format(style="plain")
# plt.xticks(rotation=45)
# plt.yticks(rotation=45)
# plt.tight_layout()
# plt.show()
# plt.Figure(figsize=(6,6))
# plt.scatter(Y_test,y_pred)
# plt.plot([Y_test.min(),Y_test.max()],[Y_test.min(),Y_test.max()],color="red",linestyle="--") #doubt
# plt.xlabel(" Actual Price (₹)")
# plt.ylabel("Predicted Price (₹)")
# plt.title("Actual vs Predicted Car Price")
# plt.grid(axis="both")
# plt.show()
# Get feature names after preprocessing
feature_names = model.named_steps["preprocessors"].get_feature_names_out()

# Get feature importance from Decision Tree
importance = model.named_steps["regressor"].feature_importances_

# Combine feature names and importance values
imp = pd.Series(importance, index=feature_names).sort_values()

# Plot feature importance
imp.plot(kind='barh', figsize=(10,8))

plt.title('Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.tight_layout()
# plt.show()
test_data=pd.DataFrame([{
    "year":2019,
    "km_driven":45000,
    "fuel":"Diesel",
    "seller_type":"Individual",
    "transmission":"Manual",
    "owner":"First Owner",
    "mileage":19.9,
    "engine":1248,
    "max_power":74,
    "torque":190,
    "seats":5
}])

prediction=model.predict(test_data)

print("Predicted Selling Price:",prediction[0])

plt.figure(figsize=(20, 10))

plot_tree(
    model.named_steps["regressor"],
    feature_names=model.named_steps["preprocessors"].get_feature_names_out(),
        max_depth=3,
    filled=True,
    rounded=True,
    fontsize=8
)
plt.tight_layout()
plt.show()