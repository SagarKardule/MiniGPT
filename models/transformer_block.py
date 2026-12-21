import tensorflow as tf
from models.attention import MultiHeadAttention


class LayerNorm(tf.Module):
    """
    Custom Layer Normalization implementation.
    This class normalizes the input across the last dimension and applies learnable scaling and shifting.
    
    """
    def __init__(self, embedding_dim, epsilon=1e-5):
        super().__init__()

        self.epsilon = epsilon

        # Learnable scale
        self.gamma = tf.Variable(
            tf.ones((embedding_dim,)),
            trainable=True,
            name="gamma"
        )


        # Learnable shift
        self.beta = tf.Variable(
            tf.zeros((embedding_dim,)),
            trainable=True,
            name="beta"
        )


    def __call__(self, x):
        # Step 1: Calculate mean
        mean = tf.reduce_mean(
            x,
            axis=-1,
            keepdims=True
        )
        # Step 2: Center the input
        centered = x - mean
        # Step 3: Calculate variance
        variance = tf.reduce_mean(
            tf.square(centered),
            axis=-1,
            keepdims=True
        )
        # Step 4: Normalize
        normalized = centered / tf.sqrt(
            variance + self.epsilon
        )
        # Step 5: Apply learnable scale and shift
        output = self.gamma * normalized + self.beta

        return output


class FeedForward(tf.Module):
    def __init__(self, embedding_dim, expansion=4):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = embedding_dim * expansion


        # First linear layer
        self.W1 = self.initialize_weight(
            self.embedding_dim,
            self.hidden_dim,
            "W1"
        )

        self.b1 = tf.Variable(
            tf.zeros((self.hidden_dim,)),
            trainable=True,
            name="b1"
        )


        # Second linear layer
        self.W2 = self.initialize_weight(
            self.hidden_dim,
            self.embedding_dim,
            "W2"
        )

        self.b2 = tf.Variable(
            tf.zeros((self.embedding_dim,)),
            trainable=True,
            name="b2"
        )

    def initialize_weight(self, input_dim, output_dim, name):
        return tf.Variable(
            tf.random.normal(
                shape=(input_dim, output_dim),
                mean=0.0,
                stddev=0.02
            ),
            trainable=True,
            name=name
        )

    def gelu(self, x):
        sqrt_two = tf.sqrt(
            tf.constant(2.0, dtype=x.dtype)
        )
        return 0.5 * x * (
            1.0 + tf.math.erf(x / sqrt_two)
        )


    def __call__(self, x):

        # Step 1: Expand dimensions
        # (B,T,C) -> (B,T,4C)
        hidden = tf.matmul(
            x,
            self.W1
        ) + self.b1


        # Step 2: Nonlinear activation
        activated = self.gelu(hidden)


        # Step 3: Project back
        # (B,T,4C) -> (B,T,C)
        output = tf.matmul(
            activated,
            self.W2
        ) + self.b2

        return output


    

class TransformerBlock(tf.Module):
    def __init__(self, embed_dim, num_heads, ff_dim_multiplier, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.layer_norm1 = LayerNorm(embed_dim)
        self.layer_norm2 = LayerNorm(embed_dim)
        self.mha = MultiHeadAttention(embed_dim, num_heads, rate)
        self.ffn = FeedForward(embed_dim, expansion=ff_dim_multiplier)
        self.attention_output_dropout = tf.keras.layers.Dropout(rate)
        self.ffn_output_dropout = tf.keras.layers.Dropout(rate)


    def __call__(self, inputs, mask=None, training=False):
        # Step 1: Layer normalization before attention
        normed_inputs = self.layer_norm1(inputs)


        # Step 2: Multi-head attention
        attention_output, attention_weights = (self.mha(normed_inputs, mask, training=training))


        # Step 3: Dropout after attention
        attention_output = self.attention_output_dropout(attention_output, training=training)


        # Step 4: Residual connection
        out1 = inputs + attention_output


        # Step 5: Layer normalization before feed-forward network
        normed_out1 = self.layer_norm2(out1)


        # Step 6: Feed-forward network
        ffn_output = self.ffn(normed_out1)


        # Step 7: Dropout after feed-forward network
        ffn_output = self.ffn_output_dropout(ffn_output, training=training)


        # Step 8: Residual connection
        return out1 + ffn_output

if __name__ == "__main__":
    embedding_dim = 64
    num_heads = 8
    ff_dim_multiplier = 4
    dropout_rate = 0.1

    transformer_block = TransformerBlock(embedding_dim, num_heads, ff_dim_multiplier, dropout_rate)

    # Example input: batch of sequences with embedding dimension
    inputs = tf.random.normal((2, 10, embedding_dim))  # (batch_size, sequence_length, embedding_dim)
    mask  = tf.ones((2, 10, 10), dtype=tf.bool)  # Example mask
    # mask = tf.ones((2, 10, 10))  # Example mask

    output = transformer_block(inputs, mask=mask, training=True)

    print("Output shape:", output.shape)  # Should be (batch_size, sequence_length, embedding_dim)
        