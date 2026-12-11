
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


def discover_associations(
    transaction_data,
    min_support=0.01,
    min_confidence=0.5
):

    # Convert transaction records into a basket matrix
    basket = pd.crosstab(
        transaction_data["TransactionID"],
        transaction_data["Product"]
    )

    # Convert values into Boolean format
    basket = basket.astype(bool)

    # Find frequent product combinations
    frequent_items = apriori(
        basket,
        min_support=min_support,
        use_colnames=True
    )

    if frequent_items.empty:
        return pd.DataFrame(), frequent_items

    # Generate association rules
    rules = association_rules(
        frequent_items,
        metric="confidence",
        min_threshold=min_confidence
    )

    if not rules.empty:
        rules["Antecedents"] = rules["antecedents"].apply(
            lambda x: ", ".join(sorted(x))
        )

        rules["Consequents"] = rules["consequents"].apply(
            lambda x: ", ".join(sorted(x))
        )

        rules = rules.sort_values(
            by="lift",
            ascending=False
        )

    return rules, frequent_items
