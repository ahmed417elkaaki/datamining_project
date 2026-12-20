import matplotlib.pyplot as plt
import pandas as pd

def plot_top_products(data, n=10):
    counts = data.groupby("product")["quantity"].sum().nlargest(n).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="barh", ax=ax)
    ax.set_xlabel("Quantity sold")
    ax.set_ylabel("")
    ax.set_title("Top products by quantity")
    fig.tight_layout()
    return fig

def plot_rules(rules, n=10):
    fig, ax = plt.subplots(figsize=(7, 4))
    if rules.empty:
        ax.text(0.5, 0.5, "No association rules found", ha="center", va="center")
        ax.axis("off")
        return fig
    view = rules.head(n).copy()
    labels = (view["antecedents"] + " → " + view["consequents"]).tolist()
    ax.barh(range(len(view)), view["lift"])
    ax.set_yticks(range(len(view)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Lift")
    ax.set_title("Top association rules by lift")
    fig.tight_layout()
    return fig


def plot_clusters(result):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    fig, ax = plt.subplots(figsize=(10, 6))

    # Get numerical customer features, excluding the cluster label
    feature_cols = result.select_dtypes(include="number").columns.drop(
        "cluster", errors="ignore"
    )

    if len(feature_cols) < 2 or len(result) < 2:
        ax.text(
            0.5, 0.5,
            "Not enough data to display clusters",
            ha="center", va="center"
        )
        ax.axis("off")
        return fig

    # Prepare and scale the data
    X = result[feature_cols].copy()
    X = X.replace([float("inf"), float("-inf")], float("nan"))
    X = X.fillna(X.median()).fillna(0)

    X_scaled = StandardScaler().fit_transform(X)

    # Reduce features to two dimensions
    pca = PCA(n_components=2)
    coordinates = pca.fit_transform(X_scaled)

    # Create plotting dataframe
    plot_data = result[["cluster"]].copy()
    plot_data["PC1"] = coordinates[:, 0]
    plot_data["PC2"] = coordinates[:, 1]

    # Plot each cluster separately
    for cluster in sorted(plot_data["cluster"].unique()):
        subset = plot_data[plot_data["cluster"] == cluster]

        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            label=f"Cluster {cluster}",
            alpha=0.7,
            s=35,
            edgecolors="white",
            linewidths=0.4
        )

        # Calculate and display cluster centre
        center_x = subset["PC1"].mean()
        center_y = subset["PC2"].mean()

        ax.scatter(
            center_x,
            center_y,
            marker="X",
            s=180,
            edgecolors="black",
            linewidths=1,
            zorder=5
        )
    explained = pca.explained_variance_ratio_ * 100
    ax.set_title("Customer Segmentation Map")
    ax.set_xlabel(
    f"Customer Behaviour Dimension 1 ({explained[0]:.1f}%)"
    )
    ax.set_ylabel(
    f"Customer Behaviour Dimension 2 ({explained[1]:.1f}%)"
    )
    ax.legend(title="Clusters")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    return fig

