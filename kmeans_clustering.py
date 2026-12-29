import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("social_media_2026.csv")
print("First 5 Rows:")
print(df.head())
print("Dataset Shape:")
print(df.shape)
print("Missing Values:")
print(df.isnull().sum())
df = df.drop_duplicates()
print("Shape after removing duplicates:")
print(df.shape)

x = df[["Likes_Received", "Views"]]
x = x.fillna(x.median())
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)
kmeans = KMeans(n_clusters=3)
kmeans.fit(x_scaled)

df["Cluster"] = kmeans.labels_
print(kmeans.cluster_centers_)
print("K-Means Cluster Results:")
print(df[["User_ID","Gender","Likes_Received","Views","Cluster"]].head())
print("Number of Users in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())

df["Gender_Code"] = df["Gender"].map({"Female": 0,"Male": 1, "Other": 2})

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df,x="Gender_Code",y="Likes_Received",hue="Cluster",s=50)
plt.xlabel("Gender")
plt.ylabel("Likes Received")
plt.xticks([0, 1, 2],["Female", "Male", "Other"])
plt.title("Gender vs Likes Received")
plt.show()

print("Gender Count:")
print(df["Gender"].value_counts())
print("Average Likes by Gender:")
print(df.groupby("Gender")["Likes_Received"].mean())
print("Total Likes by Gender:")
print(df.groupby("Gender")["Likes_Received"].sum())
print("Average Likes by Cluster and Gender:")
print(df.groupby(["Cluster", "Gender"])["Likes_Received"].mean())