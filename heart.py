import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
mydata = pd.read_csv("heart.csv")
x = mydata[["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]]
y = mydata[["target"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2)
print(x_test)
model = knn.KNeighborsRegressorClassifier(n_neighbors=2)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
print("accuracy score =",accuracy_score(y_test,y_pred))
getage = int(input("enter the age"))
getsex = int(input("enter the sex"))
getcp = int(input("enter the cp"))
gettrestbps = int(input("enter the trestbps"))
getchol = int(input("enter the cholesterol"))
getfbs = int(input("enter the fbs"))
getrestecg = int(input("enter the resteg"))
getthalach = int(input("enter the thalach"))
getexang = int(input("enter the exang"))
getoldpeak = int(input("enter the oldpeak"))
getslope = int(input("enter the slope"))
getca = int(input("enter the ca"))
getthal = int(input("enter the thal"))
result = model.predict([[getage,getsex,getcp,gettrestbps,getchol,getfbs,getrestecg,getthalach,getexang,getoldpeak,getslope,getca,getthal]])
if(result[0]==1):
    print("the patient has heart disease.")
else:
    print("the patient does not have heart disease.")    

