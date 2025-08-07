import pandas as pd
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
mydata = pd.read_csv("cancer.csv")
le = LabelEncoder()
mydata["dia_enc"]=le.fit_transform(mydata[["diagnosis"]])
x = mydata[["radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean","compactness_mean","concavity_mean","concave points_mean","symmetry_mean","fractal_dimension_mean","radius_se","texture_se","perimeter_se","area_se","smoothness_se","compactness_se","concavity_se","concave points_se","symmetry_se","fractal_dimension_se","radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst","compactness_worst","concavity_worst","concave points_worst","symmetry_worst","fractal_dimension_worst"]]
y = mydata[["dia_enc"]]
model = lm.LinearRegression()
model.fit(x,y)
print("Coefficients:",model.coef_)
print("Intercept:",model.intercept_)
getradius_mean=float(input("enter the radius"))
gettexture_mean=float(input("enter the texture"))
getperimeter_mean=float(input("enter the perimeter"))
getarea_mean=float(input("enter area"))
getsmoothness_mean=float(input("enter the smoothness"))
getcompactness_mean=float(input("enter the compactness"))
getconcavity_mean=float(input("enter the concavity"))
getconcave_points_mean=float(input("enter the concave points"))
getsymmetry_mean=float(input("enter the symmetry"))
getfractal_dimension_mean=float(input("enter the fractal dimension"))
getradius_se=float(input("enter the radius"))
gettexture_se_mean=float(input("enter the texture"))
getperimeter_se=float(input("enter the perimeter"))
getarea_se=float(input("enter area"))
getsmoothness_se=float(input("enter the smoothness"))
getcompactness_se=float(input("enter the compactness"))
getconcavity_se=float(input("enter the concavity"))
getconcave_points_se=float(input("enter the concave ponts"))
getsymmetry_se=float(input("enter the symmetry"))
getfractal_dimension_se=float(input("enter the fractal dimension"))
getradius_worst=float(input("enter the radius"))
gettexture_worst=float(input("enter the texture"))
getperimeter_worst=float(input("enter the perimeter"))
getarea_worst=float(input("enter the area"))
getsmoothness_worst=float(input("enter the smoothness"))
getcompactness_worst=float(input("enter the compactnes"))
getconcavity_worst=float(input("enter the concavity"))
getconcave_points_worst=float(input("enter the concave points"))
getsymmetry_worst=float(input("enter the symetry"))
getfractal_dimension_worst=float(input("enter the fractal dimsn"))



result=model.prdict([["radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean","compactness_mean","concavity_mean","concave points_mean","symmetry_mean","fractal_dimension_mean","radius_se","texture_se","perimeter_se","area_se","smoothness_se","compactness_se","concavity_se","concave points_se","symmetry_se","fractal_dimension_se","radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst","compactness_worst","concavity_worst","concave points_worst","symmetry_worst","fractal_dimension_worst"]])

if(result>0.5):
 print("cancerous")
else:
 print("not cancerous")
