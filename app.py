import streamlit as st
import pandas as pd
import io
from modules.preprocessing import clean_transactions, detect_columns
from modules.apriori import run_apriori
from modules.clustering import build_customer_features, run_kmeans
from utils.visualizations import plot_top_products, plot_clusters, plot_rules

st.set_page_config(page_title="Retail Mining Studio", page_icon="🛍️", layout="wide")
st.title("🛍️ Retail Mining Studio")
st.caption("Upload retail transactions, discover product associations, and segment customers.")

with st.sidebar:
    st.header("1. Upload data")
    uploaded = st.file_uploader("Choose a retail data file", type=["csv", "xls", "xlsx"])
    st.caption("Expected fields: invoice/transaction ID, product, quantity, price, and optionally customer ID/date.")
    st.divider()
    st.header("2. Data options")
    st.caption("You can map your own column names after uploading.")

if uploaded is None:
    st.info("Upload a CSV or Excel file (.csv, .xls, .xlsx) to get started.")
    st.markdown("""
    **Quick start**
    1. Use the included `sample_data/online_retail_sample.csv`, or upload your own CSV or Excel file.
    2. Confirm the detected column mappings.
    3. Explore product associations with Apriori or customer segments with K-Means.

    **Minimum requirements**
    - Apriori: transaction ID + product name.
    - K-Means: customer ID + at least one numeric transaction measure (quantity or price).
    """)
    st.stop()

try:
    file_name = uploaded.name.lower()
    file_bytes = io.BytesIO(uploaded.getvalue())

    if file_name.endswith(".csv"):
        # Try common encodings for CSV files exported from Excel.
        try:
            raw = pd.read_csv(file_bytes, encoding="utf-8-sig")
        except UnicodeDecodeError:
            file_bytes.seek(0)
            raw = pd.read_csv(file_bytes, encoding="latin1")

    elif file_name.endswith(".xls"):
        raw = pd.read_excel(file_bytes, engine="xlrd")

    elif file_name.endswith(".xlsx"):
        raw = pd.read_excel(file_bytes, engine="openpyxl")

    else:
        st.error("Unsupported file type. Please upload a .csv, .xls, or .xlsx file.")
        st.stop()

except Exception as e:
    st.error(f"Could not read the uploaded file: {e}")
    st.stop()

if raw.empty:
    st.error("The uploaded file has no rows.")
    st.stop()

st.subheader("Dataset preview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(raw):,}")
c2.metric("Columns", len(raw.columns))
c3.metric("Missing cells", f"{int(raw.isna().sum().sum()):,}")
st.dataframe(raw.head(20), use_container_width=True)

detected = detect_columns(raw)
st.subheader("Column mapping")
cols = ["(Not available)"] + list(raw.columns)
def pick(label, key, required=False):
    default = detected.get(key)
    idx = cols.index(default) if default in cols else 0
    return st.selectbox(label, cols, index=idx, key=f"map_{key}")

m1, m2, m3 = st.columns(3)
transaction_col = m1.selectbox("Transaction / invoice ID", cols, index=cols.index(detected["transaction"]) if detected.get("transaction") in cols else 0)
product_col = m2.selectbox("Product / item", cols, index=cols.index(detected["product"]) if detected.get("product") in cols else 0)
customer_col = m3.selectbox("Customer ID", cols, index=cols.index(detected["customer"]) if detected.get("customer") in cols else 0)
m4, m5, m6 = st.columns(3)
quantity_col = m4.selectbox("Quantity", cols, index=cols.index(detected["quantity"]) if detected.get("quantity") in cols else 0)
price_col = m5.selectbox("Unit price", cols, index=cols.index(detected["price"]) if detected.get("price") in cols else 0)
date_col = m6.selectbox("Invoice date (optional)", cols, index=cols.index(detected["date"]) if detected.get("date") in cols else 0)

mapping = {
    "transaction": None if transaction_col == cols[0] else transaction_col,
    "product": None if product_col == cols[0] else product_col,
    "customer": None if customer_col == cols[0] else customer_col,
    "quantity": None if quantity_col == cols[0] else quantity_col,
    "price": None if price_col == cols[0] else price_col,
    "date": None if date_col == cols[0] else date_col,
}

try:
    data, cleaning_report = clean_transactions(raw, mapping)
except ValueError as e:
    st.error(str(e))
    st.stop()

with st.expander("Preprocessing report", expanded=False):
    st.write(cleaning_report)
    st.caption("Rows with missing transaction/product values or non-positive quantities/prices are removed where applicable.")

st.divider()
tab1, tab2, tab3 = st.tabs(["Overview", "Product associations (Apriori)", "Customer segmentation (K-Means)"])

with tab1:
    st.subheader("Retail overview")
    a,b,c,d = st.columns(4)
    a.metric("Valid transaction lines", f"{len(data):,}")
    b.metric("Unique transactions", f"{data['transaction'].nunique():,}")
    b2 = data["product"].nunique()
    c.metric("Unique products", f"{b2:,}")
    d.metric("Customers", f"{data['customer'].nunique():,}" if data["customer"].notna().any() else "Not supplied")
    left,right = st.columns(2)
    with left:
        st.markdown("**Top-selling products (by quantity)**")
        st.pyplot(plot_top_products(data), clear_figure=True)
    with right:
        st.markdown("**Transaction summary**")
        summary = pd.DataFrame({
            "Metric": ["Average items per transaction", "Median items per transaction", "Total quantity"],
            "Value": [
                round(data.groupby("transaction")["quantity"].sum().mean(), 2),
                round(data.groupby("transaction")["quantity"].sum().median(), 2),
                round(data["quantity"].sum(), 2)
            ]
        })
        st.dataframe(summary, hide_index=True, use_container_width=True)

with tab2:
    st.subheader("Discover products purchased together")
    if not mapping["transaction"] or not mapping["product"]:
        st.warning("Select both a transaction ID and product column in the mapping section.")
    else:
        p1,p2,p3 = st.columns(3)
        support = p1.slider("Minimum support", 0.001, 0.20, 0.02, 0.001, format="%.3f")
        confidence = p2.slider("Minimum confidence", 0.05, 1.0, 0.30, 0.05)
        max_len = p3.slider("Maximum itemset size", 2, 5, 3)
        if st.button("Run Apriori", type="primary", key="run_apriori"):
            with st.spinner("Mining frequent itemsets and association rules..."):
                try:
                    itemsets, rules = run_apriori(data, support, confidence, max_len)
                    st.session_state["itemsets"] = itemsets
                    st.session_state["rules"] = rules
                except Exception as e:
                    st.error(f"Apriori could not run: {e}")
        if "itemsets" in st.session_state:
            itemsets = st.session_state["itemsets"]
            rules = st.session_state["rules"]
            st.markdown("**Frequent itemsets**")
            if itemsets.empty:
                st.info("No frequent itemsets found. Try lowering minimum support.")
            else:
                st.dataframe(itemsets, use_container_width=True, hide_index=True)
                st.download_button("Download frequent itemsets CSV", itemsets.to_csv(index=False).encode(), "frequent_itemsets.csv", "text/csv")
            st.markdown("**Association rules**")
            if rules.empty:
                st.info("No rules met the selected support and confidence. Try lowering the thresholds.")
            else:
                st.pyplot(plot_rules(rules), clear_figure=True)
                st.dataframe(rules, use_container_width=True, hide_index=True)
                st.download_button("Download association rules CSV", rules.to_csv(index=False).encode(), "association_rules.csv", "text/csv")


with tab3:
    st.subheader("Group customers by purchasing behaviour")

    if not mapping["customer"]:
        st.warning("Select a Customer ID column to use K-Means.")

    elif not mapping["quantity"] and not mapping["price"]:
        st.warning(
            "Select Quantity or Unit price so customer purchasing "
            "features can be calculated."
        )

    else:
        k1, k2 = st.columns(2)

        k = k1.slider("Number of clusters (K)", 2, 8, 3)
        scale = k2.checkbox("Standardize features", value=True)

        if st.button("Run K-Means", type="primary", key="run_kmeans"):
            with st.spinner("Building customer features and clustering..."):
                try:
                    features = build_customer_features(data)
                    labels, centers, metrics = run_kmeans(features, k, scale)

                    result = features.copy()
                    result["cluster"] = labels

                    st.session_state["cluster_result"] = result
                    st.session_state["cluster_metrics"] = metrics

                except Exception as e:
                    st.error(f"K-Means could not run: {e}")

        if "cluster_result" in st.session_state:
            result = st.session_state["cluster_result"]
            metrics = st.session_state["cluster_metrics"]

            x, y, z = st.columns(3)

            x.metric("Customers clustered", f"{len(result):,}")
            y.metric("Clusters", result["cluster"].nunique())

            z.metric(
                "Silhouette score",
                f"{metrics['silhouette']:.3f}"
                if metrics["silhouette"] is not None
                else "N/A"
            )

            st.subheader("Customer Cluster Map")

            st.caption(
                "Each point represents a customer. "
                "Colours indicate customer segments, while X markers "
                "represent cluster centres."
            )

            st.pyplot(plot_clusters(result), clear_figure=True)

            st.markdown("**Cluster profiles**")

            profile = result.groupby("cluster").mean(
                numeric_only=True
            ).round(2)

            st.dataframe(profile, use_container_width=True)

            st.markdown("**Customer assignments**")

            assignments = result.reset_index(names="customer_id")

            st.dataframe(assignments, use_container_width=True)

            st.download_button(
                "Download customer segments CSV",
                assignments.to_csv(index=False).encode(),
                "customer_segments.csv",
                "text/csv"
            )

st.caption("Retail Mining Studio · Educational data mining project")
