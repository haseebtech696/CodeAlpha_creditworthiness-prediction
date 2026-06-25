import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy.stats import quantile

df = pd.read_csv("project1.csv")
# print(df.head(10))

check_null = df.isnull().sum()
print(check_null)

#NEw commit added
df.fillna(df.mean(), inplace=True)
# print(df.isnull().sum())

count =0
for i in df["Hours_Studied"]:
    if i<0:
        df.replace(i, 0, inplace=True)

for i in df["Attendance_Percentage"]:
    if i<0:
        df.replace(i, 0, inplace=True)

for i in df["Final_Marks"]:
    if i<0:
        df.replace(i, 0, inplace=True)


# print(df.head(10))
# sns.boxplot(df["Attendance_Percentage"])
# plt.show()

#Detecting Outliers

q1 = df["Attendance_Percentage"].quantile(0.25)
q3 = df["Attendance_Percentage"].quantile(0.75)
IQR = q3 - q1
min_r = q1 - (1.5*IQR)
max_r = q3 + (1.5*IQR)
# print(min_r)
# print(max_r)

q1 = df["Final_Marks"].quantile(0.25)
q3 = df["Final_Marks"].quantile(0.75)
IQR = q3 - q1
min_ra = q1 - (1.5*IQR)
max_ra = q3 + (1.5*IQR)
# print(min_r)
# print(max_r)

newdataset = df[
    (df["Attendance_Percentage"] > min_r) &
    (df["Attendance_Percentage"] < max_r) &
    (df["Final_Marks"] > min_ra) &
    (df["Final_Marks"] < max_ra)
]

# sns.boxplot(newdataset["Final_Marks"])
# plt.show()

# sns.scatterplot(x = newdataset["Hours_Studied"], y = newdataset["Final_Marks"])
# plt.xlabel("Hours Studied")
# plt.ylabel("Final Marks")
# plt.show()

# sns.scatterplot( x=newdataset["Attendance_Percentage"], y=newdataset["Final_Marks"])
# plt.xlabel("Attendance Percentage")
# plt.ylabel("Final Marks")
# plt.show()

# corr= newdataset.corr()
# sns.heatmap(corr, annot=True, cmap="coolwarm")
# plt.title("Correlation Heatmap")
# plt.show()

lr = LinearRegression()

X = newdataset[["Hours_Studied", "Attendance_Percentage"]]
y = newdataset["Final_Marks"]

lr.fit(X, y)

# print("Intercept:", lr.intercept_)
# print("Coefficients:", lr.coef_)

