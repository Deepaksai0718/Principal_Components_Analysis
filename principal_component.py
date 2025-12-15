import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# -----------------------------------------------------
# 1. Load the wine dataset
# -----------------------------------------------------
df = pd.read_csv("winequality_red.csv")

# Drop non-feature columns (example: index column)
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# Keep only chemical features (exclude quality if present)
features = df.drop(columns=["quality"]) if "quality" in df.columns else df.copy()

# -----------------------------------------------------
# 2. Scale the data (required before PCA)
# -----------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# -----------------------------------------------------
# 3. Apply PCA (reduce noise + redundancy)
# Keep components explaining 95% variance
# -----------------------------------------------------
pca = PCA(n_components=0.95)  # keep components up to 95% variance
X_pca = pca.fit_transform(X_scaled)

print("Original Shape:", features.shape)
print("PCA Reduced Shape:", X_pca.shape)
print("Explained Variance (Cumulative):", pca.explained_variance_ratio_.cumsum())

# -----------------------------------------------------
# 4. Discover natural clusters using KMeans
# -----------------------------------------------------
wcss = []  # inertia for elbow method
K = range(2, 10)

for k in K:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_pca)
    wcss.append(km.inertia_)

# Elbow plot to identify natural number of clusters
plt.figure(figsize=(6,4))
plt.plot(K, wcss, marker='o')
plt.title("Elbow Method for Selecting Number of Clusters")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# Choose k manually after elbow – typically 2–4 works well for wine data
k_optimal = 2  # <-- you may adjust based on elbow result

kmeans = KMeans(n_clusters=k_optimal, random_state=42)
labels = kmeans.fit_predict(X_pca)

# -----------------------------------------------------
# 5. Visualize Clusters in PCA Space (2D)
# -----------------------------------------------------
plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap="viridis", s=25)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wine Clusters Visualized in PCA ")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()
# -----------------------------------------------------
# 6. Attach cluster labels to original dataset
# -----------------------------------------------------
df["cluster"] = labels
print(df.head())

# -----------------------------------------------------
# 7. Cluster centroids (in PCA space)
# -----------------------------------------------------
print("\nCluster Centroids in PCA Space:")
print(kmeans.cluster_centers_)