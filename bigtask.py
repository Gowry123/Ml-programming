import pandas as pd
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
mydata=pd.read_csv("bigtask.csv")
le = LabelEncoder()
mydata["Gender_enc"]=le.fit_transform(mydata[["Gender"]])
mydata["Body Type_enc"]=le.fit_transform(mydata[["Body Type"]])
x = mydata[["Age","Gender_enc","Body Type_enc","Height"]]
y = mydata[["Weight"]]
model = lm.LinearRegression()
model.fit(x,y)
m=le.fit_transform(["Male"])[0]
l=le.fit_transform(["Slim"])[0]
print(model.predict([[25,m,l,170]]))