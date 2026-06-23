import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

#Generate mall customer data
np.random.seed(42)
n = 500
df = pd.DataFrame({
    'CustomerID': range(1, n+1),
    'Age': np.random.randint(18, 70, n),
    'Annual_Income': np.random.randint(15000, 150000, n),
    'Spending_Score': np.random.randint(1, 100, n),
    'Purchase_Frequency': np.random.randint(1, 50, n),
    'Avg_Purchase_Value': np.random.uniform(20, 500, n)
})

print("Customer Dataset:")
print(df.describe())

features = ['Age', 'Annual_Income', 'Spending_Score', 'Purchase_Frequency', 'Avg_Purchase_Value']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Elbow Method to find optimal k
inertias = []
silhouettes = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km.labels_))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(K_range, inertias, 'bo-')
ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method')
ax2.plot(K_range, silhouettes, 'rs-')
ax2.set_xlabel('Number of Clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Analysis')
plt.savefig('elbow_silhouette.png', dpi=100)

#Best k = 5
best_k = 5
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['Cluster'] = km_final.fit_predict(X_scaled)

print(f"\n Cluster Sizes:")
print(df['Cluster'].value_counts().sort_index())

#PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df['PC1'] = X_pca[:, 0]
df['PC2'] = X_pca[:, 1]

colors = ['red', 'blue', 'green', 'purple', 'orange']
plt.figure(figsize=(10, 8))
for i in range(best_k):
    mask = df['Cluster'] == i
    plt.scatter(df.loc[mask, 'PC1'], df.loc[mask, 'PC2'],
                c=colors[i], label=f'Segment {i+1}', alpha=0.7, s=50)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title(f'Customer Segments (k={best_k})')
plt.legend()
plt.savefig('customer_clusters.png', dpi=100)

#Segment profiles
print("\n Segment Profiles:")
print(df.groupby('Cluster')[features].mean().round(1))
print("\n All plots saved!")