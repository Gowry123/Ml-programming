import pandas as pd
import matplotlib.pyplot as pt
import sklearn.neighbors as knn
mydata =pd.read_csv("study.csv")
print(mydata)
x = mydata[["no_of_hours"]]
y = mydata[["score"]] 
pt.scatter(x,y)
pt.show()
model = knn.KNeighborsRegressor(n_neighbors=3)
model.fit(x,y)
print(model.predict([[8]]) ) 