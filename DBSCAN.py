import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

df = pd.read_csv("customer_segmentation.csv")

print("First 5 Rows:")
print(df.head())

print("Dataset Shape:")
print(df.shape)

print("Missing Values:")
print(df.isnull().sum())

df = df.drop_duplicates()

print("Shape after removing duplicates:")
print(df.shape)

features = ["Age","Annual_Income","Spending_Score","Purchase_Frequency","Average_Order_Value","Website_Visits",
            "Loyalty_Points","Last_Purchase_Days"]

x = df[features]

scaler = StandardScaler()

x_scaled = scaler.fit_transform(x)

dbscan = DBSCAN(eps=3,min_samples=3)

df["Cluster"] = dbscan.fit_predict(x_scaled)

print("Cluster Results:")
print(df[["Customer_ID", "Cluster"]].head())


print("Customers in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())

plt.figure(figsize=(8, 5))
plt.scatter(df["Annual_Income"],df["Spending_Score"],c=df["Cluster"])
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("DBSCAN Customer Segmentation")
plt.show()