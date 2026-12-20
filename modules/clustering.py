import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def build_customer_features(data):
    valid = data.dropna(subset=["customer"]).copy()
    if valid.empty:
        raise ValueError("No usable customer IDs were found.")
    valid["line_spend"] = valid["quantity"].fillna(0) * valid["price"].fillna(0)
    grouped = valid.groupby("customer").agg(
        purchase_count=("transaction", "nunique"),
        total_quantity=("quantity", "sum"),
        total_spend=("line_spend", "sum"),
        unique_products=("product", "nunique"),
    )
    if grouped.shape[0] < 3:
        raise ValueError("At least three distinct customers are needed for clustering.")
    return grouped

def run_kmeans(features, n_clusters=3, standardize=True):
    if len(features) <= n_clusters:
        raise ValueError("The number of customers must be greater than K.")
    X = features.astype(float).copy()
    if standardize:
        X_model = StandardScaler().fit_transform(X)
    else:
        X_model = X.values
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X_model)
    score = silhouette_score(X_model, labels) if len(set(labels)) > 1 and len(X_model) > n_clusters else None
    return labels, model.cluster_centers_, {"silhouette": float(score) if score is not None else None}
