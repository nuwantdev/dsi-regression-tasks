########################################################################
# Linear Regression - Basic Template
########################################################################

# Import required Python packages
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Import sample data
my_df = pd.read_csv("./data/sample_data_regression.csv")


# Split data into input and output objects
X = my_df.drop(columns=["output"])
y = my_df["output"]


# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Instantiate the model object
regressor = LinearRegression()


# Train the model
regressor.fit(X_train, y_train)


# Asseses model accuracy
y_pred = regressor.predict(X_test)
r2_score_ = r2_score(y_test,y_pred)
print("R^2 Score: ", r2_score_)
