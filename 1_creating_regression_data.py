########################################################################
# Creating Our Data for the ABC Rgression Task
########################################################################

# Import required packages
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# Import the data
loyalty_scores = pd.read_excel(
    "data/grocery_database.xlsx", sheet_name="loyalty_scores"
)
customer_details = pd.read_excel(
    "data/grocery_database.xlsx", sheet_name="customer_details"
)
transactions = pd.read_excel("data/grocery_database.xlsx", sheet_name="transactions")

# plt.show()

# print(loyalty_scores.describe())

# print()

# print(customer_details.describe())

# print()

# print(transactions.describe())

# Create the customer level dataset
# There 870 customers and only 400 have loyality score
# Lets merge these dfs

data_for_regression = pd.merge(
    customer_details, loyalty_scores, how="left", on="customer_id"
)
print()

# Then lets focus into the transaction df, we need to aggregate by customer_id
# I am preselecting some column name (for simplycity), otherwise we need to do data preproccessing here to select the actual columns
sales_summary = (
    transactions.groupby("customer_id")
    .agg(
        {
            "sales_cost": "sum",
            "num_items": "sum",
            "transaction_id": "count",
            "product_area_id": "nunique",
        }
    )
    .reset_index()
)

# renaming columns
sales_summary.columns = [
    "customer_id",
    "total_sales",
    "total_items",
    "transaction_count",
    "product_area_count",
]

# crete a new column as average_basket_value
sales_summary["average_basket_value"] = (
    sales_summary["total_sales"] / sales_summary["transaction_count"]
)

# Merge sales_summary df to the data_for_regression df

data_for_regression = pd.merge(
    data_for_regression, sales_summary, how="inner", on="customer_id"
)


# split data based on 'customer_loyalty_score'
# customers who have the loyality score
regression_modelling = data_for_regression.loc[
    data_for_regression["customer_loyalty_score"].notna()
]
# customers who is MISSING the loyality score
regression_scores = data_for_regression.loc[
    data_for_regression["customer_loyalty_score"].isna()
]

# dropping the 'customer_loyalty_score' column
regression_scores.drop(columns=["customer_loyalty_score"], inplace=True)

print()
print(regression_modelling.shape)
print()
print(regression_scores.shape)

# Save our files
# We are using pickle module to dumping the dfs

pickle.dump(regression_modelling, open("./data/abc_regression_modelling.p", "wb"))
pickle.dump(regression_scores, open("./data/abc_regression_scoring.p", "wb"))
