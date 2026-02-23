import tensorflow as tf
from tensorflow.keras.layers import Layer

class Attention(Layer):
    def call(self, inputs):
        scores = tf.nn.softmax(
            tf.reduce_sum(inputs, axis=2), axis=1
        )
        context = tf.reduce_sum(
            inputs * tf.expand_dims(scores, -1),
            axis=1
        )
        return context
