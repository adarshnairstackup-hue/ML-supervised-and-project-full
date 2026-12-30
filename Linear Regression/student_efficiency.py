import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error

df=pd.read_excel(f"C:\Stackup\ML\Linear Regression\student_learning_efficiency.xlsx")
print(df)
print(df.dtypes)
X=df.drop(columns=["Student Name","Current Score","Score Improvement"])
print(X)
Y=df[["Current Score"]]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

model=LinearRegression().fit(X_train,Y_train)
slope=model.coef_[0]
intercept=model.intercept_
print("Slope:",slope)
print("Intercept :",intercept)
pred=model.predict(X_test)
r2=r2_score(Y_test,pred)
mse=mean_squared_error(Y_test,pred)
print("R2:",r2)
print("mse",mse)
print("Predicted current score for someone with 5 hours, 60%, prev score 23:",
      model.predict(pd.DataFrame({
          "Study Hours":[5],
          "Attendance (%)":[60],
          "Previous Score":[23],
          "Learning Efficiency (points/hour)":[10]
      })))

# fig,axs=plt.subplots(2,2,figsize=(10,7))

# # Study Hours vs Current Score
# axs[0,0].scatter(X["Study Hours"],Y,color="blue",s=5)
# axs[0,0].set_title("Study hours vs Current score before prediction",fontsize=8)
# axs[0,0].set_xlabel("Study Hours")
# axs[0,0].set_ylabel("Current Score")
# axs[0,0].grid(True)

# # Attendance vs Current Score
# axs[0,1].scatter(X["Attendance (%)"],Y,color="green",s=5)
# axs[0,1].set_title("Attendance vs Current score before prediction",fontsize=8)
# axs[0,1].set_xlabel("Attendance (%)")
# axs[0,1].set_ylabel("Current Score")
# axs[0,1].grid(True)

# # Previous Score vs Current Score
# axs[1,0].scatter(X["Previous Score"],Y,color="red",s=5)
# axs[1,0].set_title("Previous score vs Current score before prediction",fontsize=8)
# axs[1,0].set_xlabel("Previous Score")
# axs[1,0].set_ylabel("Current Score")
# axs[1,0].grid(True)

# # Learning Efficiency vs Current Score
# axs[1,1].scatter(X["Learning Efficiency (points/hour)"],Y,color="orange",s=5)
# axs[1,1].set_title("Learning efficiency vs Current score before prediction",fontsize=8)
# axs[1,1].set_xlabel("Learning Efficiency")
# axs[1,1].set_ylabel("Current Score")
# axs[1,1].grid(True)

# plt.tight_layout()
# plt.show()
# fig,axs=plt.subplots(2,2,figsize=(10,7))
# X_avg=pd.DataFrame([X.mean()]*len(X))   # all features at their mean

# # Study Hours
# X1=X_avg.copy()
# X1["Study Hours"]=X["Study Hours"].values
# X1=X1.sort_values("Study Hours")
# axs[0,0].plot(X1["Study Hours"],model.predict(X1),color="red",label="Regression line ")
# # axs[0,0].scatter(X["Study Hours"],Y,color="blue",s=5)
# # axs[0,0].set_title("Study hours vs Current score before prediction",fontsize=8)
# # axs[0,0].set_xlabel("Study Hours")
# # axs[0,0].set_ylabel("Current Score")
# # axs[0,0].grid(True)
# axs[0,0].legend()

# # Attendance
# X2=X_avg.copy()
# X2["Attendance (%)"]=X["Attendance (%)"].values
# X2=X2.sort_values("Attendance (%)")
# axs[0,1].plot(X2["Attendance (%)"],model.predict(X2),color="red",label="Regression line ")
# axs[0,1].legend()

# # Previous Score
# X3=X_avg.copy()
# X3["Previous Score"]=X["Previous Score"].values
# X3=X3.sort_values("Previous Score")
# axs[1,0].plot(X3["Previous Score"],model.predict(X3),color="red",label="Regression line ")
# axs[1,0].legend()

# # Learning Efficiency
# X4=X_avg.copy()
# X4["Learning Efficiency (points/hour)"]=X["Learning Efficiency (points/hour)"].values
# X4=X4.sort_values("Learning Efficiency (points/hour)")
# axs[1,1].plot(X4["Learning Efficiency (points/hour)"],model.predict(X4),color="red",label="Regression line ")
# axs[1,1].legend()

# plt.show()
# X_avg=pd.DataFrame([X.mean()]*len(X))   # all features at their mean

# fig,axs=plt.subplots(2,2,figsize=(10,7))

# # Study Hours
# X1=X_avg.copy() #It makes a fresh table with the same number of rows as X, where every column holds that feature's average:
# X1["Study Hours"]=X["Study Hours"].values #This replaces only the Previous Score column with the students' real values (42, 55, 48 in the example). The .values part copies them by position, row 1 to row 1, and so on. The other three columns stay at their averages
# X1=X1.sort_values("Study Hours")
# axs[0,0].scatter(X["Study Hours"],Y,color="blue",s=5,alpha=0.5,label="Original values")
# axs[0,0].plot(X1["Study Hours"],model.predict(X1),color="red",label="Regression line ")
# axs[0,0].set_xlabel("Study Hours")
# axs[0,0].set_ylabel("Current Score")
# axs[0,0].set_title("Study Hours - Linear Regression",fontsize=8)
# axs[0,0].legend()
# axs[0,0].grid(axis="both")

# # Attendance
# X2=X_avg.copy()
# X2["Attendance (%)"]=X["Attendance (%)"].values
# X2=X2.sort_values("Attendance (%)")
# axs[0,1].scatter(X["Attendance (%)"],Y,color="blue",s=5,alpha=0.5,label="Original values")
# axs[0,1].plot(X2["Attendance (%)"],model.predict(X2),color="red",label="Regression line ")
# axs[0,1].set_xlabel("Attendance (%)")
# axs[0,1].set_ylabel("Current Score")
# axs[0,1].set_title("Attendance - Linear Regression",fontsize=8)
# axs[0,1].legend()
# axs[0,1].grid(axis="both")

# # Previous Score
# X3=X_avg.copy() #It makes a fresh table with the same number of rows as X, where every column holds that feature's average:
# X3["Previous Score"]=X["Previous Score"].values #This replaces only the Previous Score column with the students' real values (42, 55, 48 in the example). The .values part copies them by position, row 1 to row 1, and so on. The other three columns stay at their averages
# X3=X3.sort_values("Previous Score")
# axs[1,0].scatter(X["Previous Score"],Y,color="blue",s=5,alpha=0.5,label="Original values")
# axs[1,0].plot(X3["Previous Score"],model.predict(X3),color="red",label="Regression line ")
# axs[1,0].set_xlabel("Previous Score")
# axs[1,0].set_ylabel("Current Score")
# axs[1,0].set_title("Previous Score - Linear Regression",fontsize=8)
# axs[1,0].legend()
# axs[1,0].grid(axis="both")

# # Learning Efficiency
# X4=X_avg.copy()
# X4["Learning Efficiency (points/hour)"]=X["Learning Efficiency (points/hour)"].values
# X4=X4.sort_values("Learning Efficiency (points/hour)")
# axs[1,1].scatter(X["Learning Efficiency (points/hour)"],Y,color="blue",s=5,alpha=0.5,label="Original values")
# axs[1,1].plot(X4["Learning Efficiency (points/hour)"],model.predict(X4),color="red",label="Regression line ")
# axs[1,1].set_xlabel("Learning Efficiency")
# axs[1,1].set_ylabel("Current Score")
# axs[1,1].set_title("Learning Efficiency - Linear Regression",fontsize=8)
# axs[1,1].legend()
# axs[1,1].grid(axis="both")

# plt.tight_layout()
# plt.show()

plt.Figure(figsize=(6,6))
plt.scatter(Y_test,pred)
plt.plot([Y_test.min(),Y_test.max()],[Y_test.min(),Y_test.max()],color="red",linestyle="--") #doubt
plt.xlabel(" Actual Price (₹)")
plt.ylabel("Predicted Price (₹)")
plt.title("Actual vs Predicted Car Price")
plt.grid(axis="both")
plt.show()

