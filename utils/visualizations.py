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
    fig, ax = plt.subplots(figsize=(7, 4))
    if {"total_spend", "purchase_count"}.issubset(result.columns):
        for cluster in sorted(result["cluster"].unique()):
            subset = result[result["cluster"] == cluster]
            ax.scatter(subset["purchase_count"], subset["total_spend"], label=f"Cluster {cluster}", alpha=0.7)
        ax.set_xlabel("Number of transactions")
        ax.set_ylabel("Total spend")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Not enough features to plot", ha="center", va="center")
    ax.set_title("Customer segments")
    fig.tight_layout()
    return fig
