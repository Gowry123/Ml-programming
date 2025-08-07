import pandas as pd
import sklearn.linear_model as lm
mydata = pd.read_csv("bodymass.csv")
x = mydata[["height" , "age" ,"bmi" , "muscle_mass" , "body_fat"]]
y = mydata[["weight"]]
model = lm.LinearRegression()
model.fit(x,y)
print("Coefficients:",model.coef_)
print("Intercept:",model.intercept_)
getheight=int(input("enter height in cms:"))
getage=int(input("enter age in year:"))
getbmi=int(input("enter bmi:"))
getmusclemass=float(input("enter muscle mass in kg"))
getbodyfat=float(input("enter body fat percentage:" ))
print(model.predict([[getheight , getage ,getbmi ,getmusclemass ,getbodyfat]]))