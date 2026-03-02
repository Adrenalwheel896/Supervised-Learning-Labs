# import the necessary libraries
import pandas as pd
import numpy as np
from stats.models.formula.api import logit
from sklearn.model_selection import train_test_split
# load nbaallelo_log.csv into a dataframe
df = pd.read_csv("nbaallelo_log.csv")# code to load csv file

# Converts the feature "game_result" to a binary feature and adds as new column "wins"
wins = df.game_result == "W"
bool_val = np.multiply(wins, 1)
wins = pd.DataFrame(bool_val, columns = ["game_result"])
wins_new = wins.rename(columns = {"game_result": "wins"})
df_final = pd.concat([df, wins_new], axis=1) 

# split the data df_final into training and test sets with a test size of 0.3 and random_state = 0
train, test = train_test_split(df_final, test_size=0.3, random_state=0) # code to split df_final into training and test sets

# construct a logistic model with wins and the target and elo_i as the predictor, using the training set
x = train[['elo_i']]
x = sm.add_constant(x)  # add constant term for intercept
y = train['wins']
lm = sm.Logit(y, x).fit() # code to construct logistic model using the logit function

# print coefficients for the model
print(lm.params)# code to return coefficients)
