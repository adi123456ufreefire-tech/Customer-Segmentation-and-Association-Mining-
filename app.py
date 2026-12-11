
import streamlit as st
import pandas as pd
import plotly.express as px

from modules.segmentation import perform_segmentation
from modules.association import discover_associations
from modules.insights import generate_recommendations


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="MarketPulse AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1020;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111A30;
}

h1, h2, h3 {
    color: #E2E8F0 !important;
}

.metric-card {
    background: linear-gradient(135deg, #182747, #202E50);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #34456B;
    margin-bottom: 10px;
}

.metric-title {
    color: #A5B4CC;
    font-size: 14px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: bold;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #34456B;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():

    customers = pd.read_csv("data/customers.csv")
    transactions = pd.read_csv("data/transactions.csv")

    return customers, transactions


try:
    customers, transactions = load_data()

except Exception as error:
    st.error(f"Unable to load datasets: {error}")
    st.info("Please run python generate_data.py first.")
    st.stop()


# ---------------- MACHINE LEARNING ----------------

@st.cache_data
def analyze_data(customer_data, transaction_data):

    segmented, profiles = perform_segmentation(
        customer_data,
        clusters=3
    )

    rules, frequent_items = discover_associations(
        transaction_data,
        min_support=0.01,
        min_confidence=0.5
    )

    return segmented, profiles, rules, frequent_items


try:
    segmented, profiles, rules, frequent_items = analyze_data(
        customers,
        transactions
    )

except Exception as error:
    st.error(f"Analysis failed: {error}")
    st.stop()


recommendations = generate_recommendations(
    profiles,
    rules
)


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 📊 MarketPulse AI")
st.sidebar.caption("Retail Intelligence Platform")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Customer Segments",
        "Association Mining",
        "Business Insights",
        "Dataset Explorer"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Analysis Settings")

st.sidebar.success("K-Means: 3 Clusters")
st.sidebar.success("Apriori: Active")
st.sidebar.caption("Support threshold: 0.01")
st.sidebar.caption("Confidence threshold: 0.50")

st.sidebar.markdown("---")
st.sidebar.caption("MarketPulse AI | Retail Analytics")


# ---------------- HEADER ----------------

st.markdown(
    "<h1>MarketPulse AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "Customer Segmentation & Association Mining Dashboard"
)

st.markdown("---")


# ---------------- HELPER FUNCTION ----------------

def metric_card(title, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.subheader("Business Performance Overview")

    total_customers = len(segmented)

    total_transactions = transactions[
        "TransactionID"
    ].nunique()

    total_products = transactions[
        "Product"
    ].nunique()

    total_rules = len(rules)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Customers",
            f"{total_customers:,}"
        )

    with col2:
        metric_card(
            "Transactions",
            f"{total_transactions:,}"
        )

    with col3:
        metric_card(
            "Products",
            f"{total_products:,}"
        )

    with col4:
        metric_card(
            "Association Rules",
            f"{total_rules:,}"
        )

    st.markdown("### Customer Intelligence")

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            profiles,
            names="Segment",
            values="CustomerCount",
            hole=0.55,
            title="Customer Segment Distribution"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1020",
            plot_bgcolor="#0B1020"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.bar(
            profiles,
            x="Segment",
            y="AnnualSpending",
            color="Segment",
            title="Average Annual Spending by Segment",
            labels={
                "AnnualSpending": "Average Spending"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1020",
            plot_bgcolor="#0B1020",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Top Product Associations")

    if not rules.empty:

        display_rules = rules[
            [
                "Antecedents",
                "Consequents",
                "support",
                "confidence",
                "lift"
            ]
        ].head(10)

        st.dataframe(
            display_rules,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No association rules were discovered.")


# ==================================================
# PAGE 2: CUSTOMER SEGMENTS
# ==================================================

elif page == "Customer Segments":

    st.subheader("Customer Segmentation Explorer")

    selected_segment = st.selectbox(
        "Select Customer Segment",
        ["All Segments"] + profiles["Segment"].tolist()
    )

    if selected_segment == "All Segments":
        filtered = segmented.copy()

    else:
        filtered = segmented[
            segmented["Segment"] == selected_segment
        ]

    st.markdown(
        f"### {len(filtered)} Customers Selected"
    )

    fig = px.scatter(
        filtered,
        x="AnnualSpending",
        y="PurchaseFrequency",
        color="Segment",
        size="Age",
        hover_data=[
            "CustomerID",
            "Age",
            "CustomerType"
        ],
        title="K-Means Customer Cluster Visualization",
        labels={
            "AnnualSpending": "Annual Spending",
            "PurchaseFrequency": "Purchase Frequency"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1020",
        plot_bgcolor="#0B1020"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Segment Profiles")

    st.dataframe(
        profiles[
            [
                "Segment",
                "CustomerCount",
                "Age",
                "AnnualSpending",
                "PurchaseFrequency"
            ]
        ].round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Segment Spending Comparison")

    fig = px.bar(
        profiles,
        x="Segment",
        y="AnnualSpending",
        color="Segment",
        title="Average Spending Across Segments"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1020",
        plot_bgcolor="#0B1020",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)


# ==================================================
# PAGE 3: ASSOCIATION MINING
# ==================================================

elif page == "Association Mining":

    st.subheader("Product Association Analysis")

    st.write(
        "Discover products that frequently appear "
        "together in customer transactions."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Frequent Itemsets",
        len(frequent_items)
    )

    col2.metric(
        "Association Rules",
        len(rules)
    )

    if not rules.empty:

        col3.metric(
            "Highest Lift",
            f"{rules['lift'].max():.2f}"
        )

    else:
        col3.metric("Highest Lift", "N/A")

    st.markdown("### Association Rules")

    if not rules.empty:

        rule_view = rules[
            [
                "Antecedents",
                "Consequents",
                "support",
                "confidence",
                "lift"
            ]
        ].copy()

        rule_view = rule_view.round(3)

        st.dataframe(
            rule_view,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Top 10 Rules by Lift")

        top_rules = rules.head(10).copy()

        top_rules["Rule"] = (
            top_rules["Antecedents"]
            + " → "
            + top_rules["Consequents"]
        )

        fig = px.bar(
            top_rules,
            x="lift",
            y="Rule",
            orientation="h",
            color="confidence",
            title="Product Association Strength",
            labels={
                "lift": "Lift",
                "confidence": "Confidence"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1020",
            plot_bgcolor="#0B1020",
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.warning(
            "No association rules satisfy the selected thresholds."
        )


# ==================================================
# PAGE 4: BUSINESS INSIGHTS
# ==================================================

elif page == "Business Insights":

    st.subheader("AI-Powered Business Recommendations")

    st.write(
        "Marketing recommendations generated "
        "from customer segments and product associations."
    )

    st.markdown("### Customer Segment Strategies")

    for _, row in profiles.iterrows():

        segment = row["Segment"]

        matching = [
            item for item in recommendations
            if item["Category"] == "Customer Segment"
            and item["Target"] == segment
        ]

        with st.expander(segment, expanded=True):

            st.write(
                f"**Customers:** {int(row['CustomerCount'])}"
            )

            st.write(
                f"**Average Spending:** ₹{row['AnnualSpending']:,.2f}"
            )

            st.write(
                f"**Average Purchase Frequency:** "
                f"{row['PurchaseFrequency']:.1f}"
            )

            if matching:
                st.success(matching[0]["Recommendation"])

    st.markdown("### Product Marketing Opportunities")

    product_recommendations = [
        item for item in recommendations
        if item["Category"] == "Product Association"
    ]

    if product_recommendations:

        for item in product_recommendations:

            st.info(
                f"**{item['Target']}** — "
                f"{item['Recommendation']}"
            )

    else:

        st.warning(
            "No product association recommendations available."
        )

    st.markdown("### Final Business Strategy")

    st.write("""
    1. Use targeted promotions for budget shoppers.
    2. Improve retention through loyalty programs.
    3. Offer exclusive deals to premium customers.
    4. Use association rules for product bundling.
    5. Improve product placement using purchase patterns.
    """)


# ==================================================
# PAGE 5: DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.subheader("Dataset Explorer")

    dataset_choice = st.selectbox(
        "Choose Dataset",
        [
            "Customer Dataset",
            "Transaction Dataset",
            "Segmented Customers"
        ]
    )

    if dataset_choice == "Customer Dataset":

        st.dataframe(
            customers,
            use_container_width=True
        )

    elif dataset_choice == "Transaction Dataset":

        st.dataframe(
            transactions,
            use_container_width=True
        )

    else:

        st.dataframe(
            segmented,
            use_container_width=True
        )

    st.markdown("### Dataset Statistics")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Customer Dataset")
        st.write(customers.describe())

    with col2:
        st.write("Transaction Dataset")
        st.write(transactions.describe(include="all"))


# ---------------- FOOTER ----------------

st.markdown("---")

st.caption(
    "MarketPulse AI | Customer Intelligence "
    "& Retail Analytics | Powered by Python"
)
