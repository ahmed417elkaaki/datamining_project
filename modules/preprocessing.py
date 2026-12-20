import pandas as pd

ALIASES = {
    "transaction": ["invoiceno", "invoice", "transactionid", "transaction", "orderid", "order"],
    "product": ["description", "product", "item", "productname", "stockcode"],
    "customer": ["customerid", "customer", "userid", "clientid"],
    "quantity": ["quantity", "qty", "units"],
    "price": ["unitprice", "price", "unitcost", "cost"],
    "date": ["invoicedate", "date", "orderdate", "transactiondate"],
}

def _norm(value):
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())

def detect_columns(df):
    normalized = {_norm(c): c for c in df.columns}
    found = {}
    for key, aliases in ALIASES.items():
        found[key] = next((normalized[a] for a in aliases if a in normalized), None)
    return found

def clean_transactions(raw, mapping):
    if not mapping.get("transaction") or not mapping.get("product"):
        raise ValueError("Apriori requires a transaction/invoice ID column and a product/item column.")
    df = pd.DataFrame()
    df["transaction"] = raw[mapping["transaction"]].astype("string").str.strip()
    df["product"] = raw[mapping["product"]].astype("string").str.strip()
    if mapping.get("customer"):
        df["customer"] = raw[mapping["customer"]].astype("string").str.strip()
        df.loc[df["customer"].isin(["", "nan", "None", "<NA>"]), "customer"] = pd.NA
    else:
        df["customer"] = pd.NA
    if mapping.get("quantity"):
        df["quantity"] = pd.to_numeric(raw[mapping["quantity"]], errors="coerce")
    else:
        df["quantity"] = 1.0
    if mapping.get("price"):
        df["price"] = pd.to_numeric(raw[mapping["price"]], errors="coerce")
    else:
        df["price"] = 0.0
    if mapping.get("date"):
        df["date"] = pd.to_datetime(raw[mapping["date"]], errors="coerce")
    else:
        df["date"] = pd.NaT

    before = len(df)
    df = df.dropna(subset=["transaction", "product"])
    df = df[(df["transaction"].str.len() > 0) & (df["product"].str.len() > 0)]
    after_ids = len(df)
    df = df.dropna(subset=["quantity"])
    df = df[df["quantity"] > 0]
    after_qty = len(df)
    if mapping.get("price"):
        df = df.dropna(subset=["price"])
        df = df[df["price"] >= 0]
    df["product"] = df["product"].str.strip()
    report = {
        "Uploaded rows": before,
        "Removed missing transaction/product": before - after_ids,
        "Removed invalid/non-positive quantity": after_ids - after_qty,
        "Valid transaction lines": len(df),
        "Unique transactions": int(df["transaction"].nunique()),
        "Unique products": int(df["product"].nunique()),
    }
    return df.reset_index(drop=True), report
