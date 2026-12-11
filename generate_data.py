import pandas as pd
import numpy as np
import os

np.random.seed(42)

os.makedirs("data", exist_ok=True)

customers = []
transactions = []

products = [
    "Laptop", "Mouse", "Keyboard", "Monitor",
    "Headphones", "Phone", "Charger",
    "Smartwatch", "Tablet", "Speaker",
    "Camera", "USB Drive"
]

for customer_id in range(1, 501):

    age = np.random.randint(18, 65)

    customer_type = np.random.choice(
        ["Budget", "Regular", "Premium"],
        p=[0.35, 0.45, 0.20]
    )

    if customer_type == "Budget":
        spending = np.random.randint(500, 5000)
        frequency = np.random.randint(1, 5)

    elif customer_type == "Regular":
        spending = np.random.randint(5000, 20000)
        frequency = np.random.randint(5, 15)

    else:
        spending = np.random.randint(20000, 60000)
        frequency = np.random.randint(15, 30)

    customers.append({
        "CustomerID": customer_id,
        "Age": age,
        "AnnualSpending": spending,
        "PurchaseFrequency": frequency,
        "CustomerType": customer_type
    })

    for transaction_number in range(frequency):

        transaction_id = f"T{customer_id}_{transaction_number}"

        if customer_type == "Budget":
            selected = np.random.choice(
                products, size=np.random.randint(1, 4),
                replace=False
            )
        elif customer_type == "Regular":
            selected = np.random.choice(
                products, size=np.random.randint(2, 5),
                replace=False
            )
        else:
            selected = np.random.choice(
                products, size=np.random.randint(3, 6),
                replace=False
            )

        for product in selected:
            transactions.append({
                "TransactionID": transaction_id,
                "CustomerID": customer_id,
                "Product": product
            })

customers_df = pd.DataFrame(customers)
transactions_df = pd.DataFrame(transactions)

customers_df.to_csv("data/customers.csv", index=False)
transactions_df.to_csv("data/transactions.csv", index=False)

print("Dataset generated successfully!")
print("Total Customers:", len(customers_df))
print("Total Transactions:", transactions_df["TransactionID"].nunique())
print("Total Purchase Records:", len(transactions_df))
