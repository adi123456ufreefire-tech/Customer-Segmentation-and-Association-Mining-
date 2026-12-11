
def generate_recommendations(profiles, rules):

    recommendations = []

    # Recommendations for customer segments
    for _, row in profiles.iterrows():

        segment = row["Segment"]
        spending = row["AnnualSpending"]
        frequency = row["PurchaseFrequency"]

        if segment == "Budget Shoppers":

            message = (
                "Offer discount coupons, bundle deals "
                "and affordable product combinations."
            )

        elif segment == "Regular Customers":

            message = (
                "Introduce loyalty points, personalized "
                "offers and repeat purchase rewards."
            )

        else:

            message = (
                "Provide premium memberships, exclusive "
                "products and personalized VIP offers."
            )

        recommendations.append({
            "Category": "Customer Segment",
            "Target": segment,
            "Recommendation": message
        })

    # Recommendations based on association rules
    if not rules.empty:

        top_rules = rules.head(5)

        for _, rule in top_rules.iterrows():

            recommendation = (
                f"When customers purchase "
                f"{rule['Antecedents']}, "
                f"recommend {rule['Consequents']}."
            )

            recommendations.append({
                "Category": "Product Association",
                "Target": rule["Antecedents"],
                "Recommendation": recommendation
            })

    return recommendations
