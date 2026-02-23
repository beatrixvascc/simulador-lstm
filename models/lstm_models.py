from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Bidirectional, Input
from models.lstm_layers import Attention

def lstm_simple(input_shape):
    model = Sequential([
        LSTM(64, input_shape=input_shape),
        Dense(1, activation="sigmoid")
    ])
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return model

def lstm_stacked(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        LSTM(32),
        Dense(1, activation="sigmoid")
    ])
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return model

def lstm_bidirectional(input_shape):
    model = Sequential([
        Bidirectional(LSTM(64), input_shape=input_shape),
        Dense(1, activation="sigmoid")
    ])
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return model

def lstm_attention(input_shape):
    inputs = Input(shape=input_shape)
    x = LSTM(64, return_sequences=True)(inputs)
    x = Attention()(x)
    outputs = Dense(1, activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return model
