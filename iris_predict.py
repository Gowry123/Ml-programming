import joblib
model=joblib.load("iris_model.pkl")
getSepalLengthCm = int(input("enter the sepal length "))
getSepalWidthCm = int(input("enter the sepal width"))
getPetalLengthCm = int(input("enter the petal length "))
getPetalWidthCm = int(input("enter the petal width "))
result = model.predict([[getSepalLengthCm,getSepalWidthCm,getPetalLengthCm,getPetalWidthCm]])
print(result)