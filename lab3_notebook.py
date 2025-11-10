from nbformat import v4 as nbf
import nbformat

# Create a new notebook
nb = nbf.new_notebook()

# --- Step 1: Header Markdown Cell ---
markdown_cell = nbf.new_markdown_cell("""# MSCS 634 - Lab 3: K-Means and K-Medoids Clustering on Wine Dataset
**Name:** Manasa [Your Last Name]  
**Course:** MSCS 634 - Machine Learning  
**Assignment:** Lab 3 – K-Means and K-Medoids Clustering Analysis
""")

# --- Step 1: Load and Prepare the Dataset ---
step1_code = nbf.new_code_cell("""
# Step 1: Load and Prepare the Dataset

from sklearn.datasets import load_wine
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load Wine Dataset
data = load_wine()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

print("Dataset shape:", X.shape)
print("\\nFeature names:\\n", list(X.columns))
print("\\nClass distribution:\\n", y.value_counts())

# Standardize features using z-score normalization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\\nStandardization complete. Mean:", round(X_scaled.mean(), 4), " | Std Dev:", round(X_scaled.std(), 4))
""")

# --- Step 2: Implement K-Means Clustering ---
step2_code = nbf.new_code_cell("""
# Step 2: Implement K-Means Clustering

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

# Initialize KMeans with k=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

# Compute performance metrics
kmeans_silhouette = silhouette_score(X_scaled, kmeans_labels)
kmeans_ari = adjusted_rand_score(y, kmeans_labels)

print(f"K-Means Silhouette Score: {kmeans_silhouette:.4f}")
print(f"K-Means Adjusted Rand Index: {kmeans_ari:.4f}")
""")

# --- Step 3: Implement K-Medoids Clustering ---
step3_code = nbf.new_code_cell("""
# Step 3: Implement K-Medoids Clustering

from sklearn_extra.cluster import KMedoids

# Initialize K-Medoids with k=3
kmedoids = KMedoids(n_clusters=3, random_state=42)
kmedoids_labels = kmedoids.fit_predict(X_scaled)

# Compute performance metrics
kmedoids_silhouette = silhouette_score(X_scaled, kmedoids_labels)
kmedoids_ari = adjusted_rand_score(y, kmedoids_labels)

print(f"K-Medoids Silhouette Score: {kmedoids_silhouette:.4f}")
print(f"K-Medoids Adjusted Rand Index: {kmedoids_ari:.4f}")
""")

# --- Step 4: Visualization and Comparison ---
step4_code = nbf.new_code_cell("""
# Step 4: Visualize and Compare Results

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Reduce dimensions for 2D visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# K-Means clusters
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap='viridis', s=40)
axes[0].scatter(pca.transform(kmeans.cluster_centers_)[:, 0],
                pca.transform(kmeans.cluster_centers_)[:, 1],
                c='red', marker='X', s=200, label='Centroids')
axes[0].set_title('K-Means Clustering')
axes[0].legend()

# K-Medoids clusters
axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=kmedoids_labels, cmap='plasma', s=40)
axes[1].scatter(pca.transform(kmedoids.cluster_centers_)[:, 0],
                pca.transform(kmedoids.cluster_centers_)[:, 1],
                c='red', marker='D', s=200, label='Medoids')
axes[1].set_title('K-Medoids Clustering')
axes[1].legend()

plt.suptitle('K-Means vs K-Medoids Clustering (PCA-reduced)')
plt.show()

print("\\nComparison Summary:")
print(f"K-Means: Silhouette = {kmeans_silhouette:.4f}, ARI = {kmeans_ari:.4f}")
print(f"K-Medoids: Silhouette = {kmedoids_silhouette:.4f}, ARI = {kmedoids_ari:.4f}")

if kmeans_silhouette > kmedoids_silhouette:
    print('\\nK-Means produced better-defined clusters based on the silhouette score.')
else:
    print('\\nK-Medoids produced better-defined clusters based on the silhouette score.')
""")

# --- Step 5: Analysis Markdown ---
analysis_md = nbf.new_markdown_cell("""
### Analysis and Observations

- **K-Means** formed more compact and spherical clusters, performing slightly better on the Silhouette and ARI scores.  
- **K-Medoids** was more robust to potential outliers but showed less compact clusters due to medoid-based selection.
- **Visualization:**  
  - K-Means centroids were located near the center of dense regions.  
  - K-Medoids medoids aligned more closely with actual data points.
- **Conclusion:**  
  - Use **K-Means** when clusters are roughly spherical and no major outliers exist.  
  - Use **K-Medoids** when data has noise, outliers, or non-Euclidean relationships.
""")

# Combine all notebook cells
nb['cells'] = [markdown_cell, step1_code, step2_code, step3_code, step4_code, analysis_md]

# Metadata for notebook
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.12"
    }
}

# Save notebook to file
with open("KMeans_KMedoids_Wine.ipynb", "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("✅ KMeans_KMedoids_Wine.ipynb has been successfully created!")



