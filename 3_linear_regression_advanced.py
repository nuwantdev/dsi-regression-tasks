########################################################################
# Linear Regression Advanced - ABC Grocery Store
########################################################################

# Import required packages
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_selection import RFECV

# Import sample data
data_for_model = pickle.load(open("./data/abc_regression_modelling.p", "rb"))

# --------------------
# Drop uneccessary columns
# --------------------
data_for_model.drop(columns=["customer_id"], inplace=True)

# --------------------
# Shuffle data (This may or maynot be effect, but do this as a best practice)
# --------------------
data_for_model = shuffle(data_for_model, random_state=42)

# --------------------
# Deal with missing values (Since there are small number of missing values, we can drop them)
# --------------------
data_for_model.dropna(how="any", inplace=True)

# --------------------
# Deal with outliers
# ----------------------
# 1. Plot and see columns
# print(plt.style.available)
plt.style.use("seaborn-v0_8-paper")
data_for_model.plot(
    kind="box", subplots=True, sharey=False, figsize=(12, 8), layout=(2, 4)
)

plt.tight_layout()
plt.savefig(fname="outlier_investigation.png")
# plt.show()

# 2. see the statistical information
outlier_investigation = data_for_model.describe()

outlier_columns = [
    "distance_from_store",
    # "credit_score",
    "total_sales",
    "total_tems",
    # "transaction_count",
    # "product_area_count",
    # "average_basket_value",
]

for col in outlier_columns:
    q1 = data_for_model[col].quantile(0.25)
    q3 = data_for_model[col].quantile(0.75)
    iqr = q3 - q1
    lower_boundary = q1 - 1.5 * iqr
    upper_boundary = q3 + 1.5 * iqr

    outlier_condition = (data_for_model[col] < lower_boundary) | (
        data_for_model[col] > upper_boundary
    )
    outliers = data_for_model[outlier_condition].index

    len_outliers = len(outliers)

    print(f"{len_outliers} detected in column {col}")
    data_for_model[col] = data_for_model[col].drop(outliers)

# --------------------
# Split input variable and output variable
# ----------------------
X = data_for_model.drop(columns=["customer_loyalty_score"])
y = data_for_model[["customer_loyalty_score"]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# --------------------
# Deal with categorical variables
# ----------------------
# print()
# print(y.head())


# --------------------
# Feature Selection
# ----------------------


# --------------------
# Model training
# ----------------------
