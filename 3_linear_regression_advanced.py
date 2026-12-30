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
# print()
# print(outlier_investigation.isna().sum())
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
    min_border = q1 - 1.5 * iqr
    max_border = q3 + 1.5 * iqr

    outlier_condition = (data_for_model[col] < min_border) | (
        data_for_model[col] > max_border
    )
    outliers = data_for_model[outlier_condition].index

    len_outliers = len(outliers)

    print(f"{len_outliers} detected in column {col}")
    data_for_model[col].drop(outliers, inplace=True)


# --------------------
# Split input variable and output variable
# ----------------------
X = data_for_model.drop(columns=["customer_loyalty_score"])
y = data_for_model["customer_loyalty_score"]




X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------
# Deal with categorical variables
# ----------------------
categorical_vars = ['gender']
one_hot_encoder = OneHotEncoder(sparse_output=False,drop='first')

encoder_vars_array = one_hot_encoder.fit_transform(X_train[categorical_vars])
encoder_feature_names = one_hot_encoder.get_feature_names_out(categorical_vars)
encoder_vars_df = pd.DataFrame(data=encoder_vars_array, columns=encoder_feature_names)

print()
print('$$$$$$$$$$')
print(encoder_vars_df.sample(10))
#X_new = pd.concat([X.reset_index(drop=True), encoder_vars_df.reset_index(drop=True)])
#X_new.drop(columns = categorical_vars, inplace=True)



# X_train = pd.concat([X_train.reset_index(drop=True), X_train_encoded.reset_index(drop=True)])
# X_train.drop(columns=categorical_vars,inplace=True)



# X_test_encoded = pd.DataFrame(data=X_test_encoded, columns=encoder_feature_names)
# X_test = pd.concat([X_test.reset_index(drop=True), X_test_encoded.reset_index(drop=True)])
# X_test.drop(columns=categorical_vars,inplace=True)

# print()
# print(X_train)

# print()
#print(X_test)

# --------------------
# Feature Selection
# ----------------------


# --------------------
# Model training
# ----------------------
