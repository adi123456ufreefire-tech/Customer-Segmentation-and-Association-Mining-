
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def perform_segmentation(data, clusters=3):

    features = [
        "Age",
        "AnnualSpending",
        "PurchaseFrequency"
    ]

    X = data[features].copy()

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=clusters,
        random_state=42,
        n_init=10
    )

    data = data.copy()
    data["Cluster"] = model.fit_predict(scaled_data)

    profiles = data.groupby("Cluster").agg({
        "Age": "mean",
        "AnnualSpending": "mean",
        "PurchaseFrequency": "mean",
        "CustomerID": "count"
    }).rename(columns={
        "CustomerID": "CustomerCount"
    }).reset_index()

    # Give clusters understandable business labels
    spending_order = profiles.sort_values(
        "AnnualSpending"
    )["Cluster"].tolist()

    labels = {
        spending_order[0]: "Budget Shoppers",
        spending_order[1]: "Regular Customers",
        spending_order[2]: "Premium Customers"
    }

    data["Segment"] = data["Cluster"].map(labels)
    profiles["Segment"] = profiles["Cluster"].map(labels)

    return data, profiles
