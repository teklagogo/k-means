import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cluster import DBSCAN, AffinityPropagation
from sklearn.preprocessing import StandardScaler

# Load real stars dataset
stars_data = pd.read_csv("https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Stars.csv")
temp = stars_data['Temperature (K)'].values
lum = stars_data['Luminosity (L/Lo)'].values
rad = stars_data['Radius (R/Ro)'].values

# Vector representation
data_points = np.column_stack([temp, lum, rad])
data_points = StandardScaler().fit_transform(data_points)  # normalize for clustering

# ---- K-MEANS from scratch ----
def init_centers(k, data):
    idx = np.random.choice(len(data), k, replace=False)
    return data[idx]

def compute_distance(p1, p2, norm_type):
    diff = p1 - p2
    if norm_type == 'L2':      # Euclidean
        return np.sqrt(np.sum(diff**2))
    elif norm_type == 'L1':    # Manhattan
        return np.sum(np.abs(diff))
    elif norm_type == 'Linf':  # Chebyshev
        return np.max(np.abs(diff))

def assign_clusters(data, centers, norm_type):
    assignments = [[] for _ in centers]
    for pt in data:
        distances = [compute_distance(pt, c, norm_type) for c in centers]
        idx = np.argmin(distances)
        assignments[idx].append(pt)
    return assignments

def recalc_centers(assignments):
    return np.array([np.mean(a, axis=0) if len(a) > 0 else np.zeros_like(assignments[0][0]) for a in assignments])

def kmeans_scratch(data, k, norm_type, max_iter=100):
    centers = init_centers(k, data)
    for _ in range(max_iter):
        assignments = assign_clusters(data, centers, norm_type)
        new_centers = recalc_centers(assignments)
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return centers, assignments

# ---- Apply clustering with 3 norms ----
norms = ['L2', 'L1', 'Linf']
num_clusters = 6
cluster_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F']

fig = plt.figure(figsize=(18,5))

for i, norm in enumerate(norms):
    centers, clusters = kmeans_scratch(data_points, num_clusters, norm)
    ax = fig.add_subplot(1, 3, i+1, projection='3d')
    for idx, clust in enumerate(clusters):
        if len(clust) > 0:
            c_arr = np.array(clust)
            ax.scatter(c_arr[:,0], c_arr[:,1], c_arr[:,2], color=cluster_colors[idx], alpha=0.6, label=f'Cluster {idx+1}')
    ax.scatter(centers[:,0], centers[:,1], centers[:,2], color='black', marker='*', s=200, edgecolors='yellow')
    ax.set_title(f'KMeans (Norm={norm})')
    ax.set_xlabel('Temperature')
    ax.set_ylabel('Luminosity')
    ax.set_zlabel('Radius')
    ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

# ---- DBSCAN (scikit-learn) ----
db = DBSCAN(eps=1.5, min_samples=5)
labels_db = db.fit_predict(data_points)
plt.scatter(data_points[:,0], data_points[:,1], c=labels_db, cmap='rainbow')
plt.title("DBSCAN Clustering (2D projection)")
plt.xlabel("Temperature")
plt.ylabel("Luminosity")
plt.show()

# ---- Affinity Propagation (scikit-learn) ----
ap = AffinityPropagation(random_state=0)
labels_ap = ap.fit_predict(data_points)
plt.scatter(data_points[:,0], data_points[:,1], c=labels_ap, cmap='rainbow')
plt.title("Affinity Propagation Clustering (2D projection)")
plt.xlabel("Temperature")
plt.ylabel("Luminosity")
plt.show()
