import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

def run_apriori(data, min_support=0.02, min_confidence=0.3, max_len=3):
    baskets = data.groupby("transaction")["product"].apply(lambda x: sorted(set(x.dropna().astype(str)))).tolist()
    baskets = [basket for basket in baskets if basket]
    if len(baskets) < 2:
        raise ValueError("At least two non-empty transactions are required.")
    encoder = TransactionEncoder()
    matrix = encoder.fit(baskets).transform(baskets)
    basket_df = pd.DataFrame(matrix, columns=encoder.columns_)
    if basket_df.shape[1] == 0:
        raise ValueError("No products were found.")
    frequent = apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    if frequent.empty:
        return pd.DataFrame(columns=["itemsets", "support"]), pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift"])
    frequent["itemsets"] = frequent["itemsets"].apply(lambda s: ", ".join(sorted(s)))
    frequent = frequent.sort_values("support", ascending=False).reset_index(drop=True)
    raw_frequent = apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    try:
        rules = association_rules(raw_frequent, metric="confidence", min_threshold=min_confidence)
    except ValueError:
        rules = pd.DataFrame()
    if rules.empty:
        rules_out = pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift"])
    else:
        rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
        rules_out = rules[["antecedents","consequents","support","confidence","lift"]].sort_values(["lift","confidence"], ascending=False).round(4).reset_index(drop=True)
    return frequent.round({"support":4}), rules_out
