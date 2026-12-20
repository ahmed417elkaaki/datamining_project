# Retail Mining Studio

A small Streamlit data-mining app for retail transaction CSV files.

## Features
- Upload and preview a CSV.
- Map the uploaded file's columns to the app's expected fields.
- Basic transaction cleaning and a preprocessing report.
- Apriori frequent itemsets and association rules (support, confidence, lift).
- K-Means customer segmentation using transaction count, total quantity, total spend, and unique products.
- Download mined results as CSV.

## Run locally
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown by Streamlit (usually http://localhost:8501).

## CSV format
Minimum for Apriori:
- one transaction/invoice ID column
- one product/item column

For customer segmentation:
- customer ID
- quantity and/or unit price (missing quantity defaults to 1; missing price defaults to 0)

Optional:
- invoice date

The column mapping controls allow different column names. Each row should represent one product line in one transaction. If your source data has multiple rows for the same product in the same transaction, the basket miner treats it as one product occurrence.

## Notes / limitations
- The sample dataset is synthetic and only intended to test the interface.
- Returned association rules are patterns in the uploaded data, not proof that one product causes another to be purchased.
- K-Means uses four aggregate customer features. For meaningful segmentation, use a dataset with multiple customers and enough transactions.
- Cancelled invoices, returns, and negative quantities are excluded by the basic cleaning logic.
