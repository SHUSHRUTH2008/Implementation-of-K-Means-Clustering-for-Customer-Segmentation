# Implementation-of-K-Means-Clustering-for-Customer-Segmentation

## AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Start the program.
2. Import the required libraries (numpy, pandas, matplotlib.pyplot, and KMeans).
3. Load the Mall_Customers.csv dataset and select Annual Income (k$) and Spending Score (1-100) as features.
4. Find the optimal K by plotting WCSS values for K=1 to 10 using the Elbow Method (optimal K=5).
5. Train the K-Means model with K=5 and predict the cluster labels for each customer.
6. Plot the 5 customer clusters along with their centroids on a scatter plot.
7. Stop the program.

## Program:
```
/*
Program to implement the K Means Clustering for Customer Segmentation.
Developed by: SHUSHRUTH M
RegisterNumber: 212225243002
*/

```
```


# Step 1: Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files
from sklearn.cluster import KMeans

# Step 2: Upload dataset
uploaded = files.upload()
df = pd.read_csv(next(iter(uploaded)))

# Step 3: Clean column names
df.columns = df.columns.str.strip()

# Step 4: Display dataset
print("Mall Customer Dataset:")
print(df.head())

print("\nAvailable Columns:")
print(df.columns.tolist())

# Step 5: Select input features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Step 6: Find WCSS using Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42,
        n_init=10
    )
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Step 7: Plot Elbow Graph
plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('The Elbow Method')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 8: Apply K-Means Clustering
kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42,
    n_init=10
)

y_kmeans = kmeans.fit_predict(X)

# Step 9: Add cluster column
df['Cluster'] = y_kmeans

print("\nFirst 10 Rows of Clustered Customer Data:")
print(df.head(10))

# Step 10: Cluster Summary
print("\nCluster Summary:")
print(
    df.groupby('Cluster')[
        ['Annual Income (k$)', 'Spending Score (1-100)']
    ].agg(['count', 'mean']).round(2)
)

# Step 11: Visualize Clusters
plt.figure(figsize=(9, 5))

colors = ['red', 'blue', 'green', 'cyan', 'magenta']

labels = [
    'Cluster 1',
    'Cluster 2',
    'Cluster 3',
    'Cluster 4',
    'Cluster 5'
]

for i in range(5):
    plt.scatter(
        X[y_kmeans == i, 0],
        X[y_kmeans == i, 1],
        s=80,
        c=colors[i],
        label=labels[i]
    )

# Plot centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=250,
    c='yellow',
    edgecolor='black',
    marker='*',
    label='Centroids'
)

plt.title('K-Means Clustering for Customer Segmentation')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.tight_layout()
plt.show()

```

## Output:

<img width="1315" height="627" alt="image" src="https://github.com/user-attachments/assets/d44c9e4e-02f8-4d29-8519-839f32e91699" />
<img width="692" height="427" alt="image" src="https://github.com/user-attachments/assets/0ec3b8b3-2cef-440e-adfd-b2722e1331b4" />
<img width="715" height="157" alt="image" src="https://github.com/user-attachments/assets/9bc3bcbc-9855-437d-9b51-bdbf4dc9f002" />
<img width="936" height="496" alt="image" src="https://github.com/user-attachments/assets/94af4675-d065-45c6-8b46-768b71e38d0a" />

## Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
