# Introduction
# LSTMs are very powerful in sequence prediction problems because they’re able to store past information.
# This is important in our case because the previous price of a stock is crucial in predicting its future price.
# Amin Zayeromali   ===> Linkedin Profile : https://ir.linkedin.com/in/aminzayeromali

# Import Python libs
from keras.layers import Dropout
from keras.layers import LSTM
from keras.layers import Dense
from keras.models import Sequential
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib.pyplot as plt
import pandas as pd


# Load Dataset from CSV Files ( Stock Price - Shapna )
# BOLT-OPT: Read file once. Used for both train and test logic.
dataset_train = pd.read_csv('shapna.csv')
training_set = dataset_train.iloc[:, 1:2].values

# Show Dataset Head
dataset_train.head()

# Feature Scaling
sc = MinMaxScaler(feature_range=(0, 1))
training_set_scaled = sc.fit_transform(training_set)

# Creating Data with Timesteps
# BOLT-OPT: Use vectorized sliding window instead of Python loop for speed and readability
# Original logic used range(60, 2400). We preserve this limit dynamically.
train_limit = 2400
if train_limit > len(training_set_scaled):
    train_limit = len(training_set_scaled)

# We want windows of 60.
# X[i] is [i-60 : i], y[i] is [i]
# We take data up to train_limit.
train_data = training_set_scaled[:train_limit]
# Create windows of size 61 (60 features + 1 target)
# Actually, y is the value at index i, X is previous 60.
# Using sliding_window_view on flat data
windows = sliding_window_view(train_data.flatten(), window_shape=61)
# X is the first 60 columns of the window, y is the last column
X_train = windows[:, :-1]
y_train = windows[:, -1]

# Reshape for LSTM (samples, time_steps, features)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))


# Building the LSTM

regressor = Sequential()

regressor.add(LSTM(units=50, return_sequences=True,
              input_shape=(X_train.shape[1], 1)))
regressor.add(Dropout(0.2))

regressor.add(LSTM(units=50, return_sequences=True))
regressor.add(Dropout(0.2))

regressor.add(LSTM(units=50, return_sequences=True))
regressor.add(Dropout(0.2))

regressor.add(LSTM(units=50))
regressor.add(Dropout(0.2))

regressor.add(Dense(units=1))

regressor.compile(optimizer='adam', loss='mean_squared_error')
regressor.fit(X_train, y_train, epochs=100, batch_size=32)


# Predicting Future Stock using the Test Set
# BOLT-OPT: Reusing loaded dataset_train instead of reading file again
dataset_test = dataset_train # Logic assumes test set is the same file
real_stock_price = dataset_test.iloc[:, 1:2].values

# BOLT-OPT: Optimize inputs creation without huge concatenation
# Original: inputs = dataset_total[len(dataset_total) - len(dataset_test) - 60:].values
# This effectively takes the last 60 items of the 'first copy' and the whole 'second copy'.
# Since copies are identical, it is data[-60:] + data[:]
inputs = dataset_train['open'].values
inputs = np.concatenate((inputs[-60:], inputs), axis=0)
inputs = inputs.reshape(-1, 1)
inputs = sc.transform(inputs)

# BOLT-OPT: Vectorized X_test creation
# Original loop: range(60, 2450). 2450 is roughly len(inputs).
# Ensure we don't go out of bounds
test_limit = 2450
if test_limit > len(inputs):
    test_limit = len(inputs)

# Create windows from inputs
# We need windows ending at 60 up to test_limit-1?
# range(60, 2450) means i=60..2449.
# X_test[0] = inputs[0:60].
# inputs size is len(data) + 60.
# So we can just use sliding_window_view again.
inputs_windows = sliding_window_view(inputs.flatten(), window_shape=60)
# The loop range(60, 2450) generates 2450-60 = 2390 items.
# inputs_windows has shape (len(inputs) - 60 + 1, 60).
# len(inputs) = 2426 + 60 = 2486.
# windows count = 2486 - 60 + 1 = 2427.
# We want indices corresponding to i=60..2449.
# i=60 -> inputs[0:60] -> window index 0.
# i=2449 -> inputs[2389:2449] -> window index 2389.
# So we want windows[0 : test_limit - 60].
X_test = inputs_windows[:test_limit - 60]

X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
predicted_stock_price = regressor.predict(X_test)
predicted_stock_price = sc.inverse_transform(predicted_stock_price)


# Plotting the Results
plt.plot(real_stock_price, color='black', label='Shapna Stock Price')
plt.plot(predicted_stock_price, color='green',
         label='Predicted Shapna Stock Price')
plt.title('Shapna Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Shapna Stock Price')
plt.legend()
# plt.show()
plt.savefig('prediction.png')
