import tensorflow as tf

class MultiHeadAttention(tf.Module):
    """
    Multi-Head Attention layer as described in "Attention is All You Need" (Vaswani et al., 2017).

    Args:
        embedding_dim (int): The dimensionality of the input embeddings.
        num_heads (int): The number of attention heads.
        dropout_rate (float): The rate of dropout to apply to the attention weights.

        
    Attributes:
        embedding_dim (int): The dimensionality of the input embeddings.
        num_heads (int): The number of attention heads.
        head_dim (int): The dimensionality of each attention head.
        dropout_rate (float): The rate of dropout to apply to the attention weights.
        attention_dropout (tf.keras.layers.Dropout): The dropout layer for attention weights.

    Methods:
        apply_attention_mask(scores, mask): Applies the attention mask to the attention scores. 
        softmax(x): Computes the softmax of the input tensor along the last axis.
        scaled_dot_product_attention(Q, K, V, mask=None, attention_dropout=None, training=False): Computes the scaled dot-product attention.
        split_heads(x): Splits the input tensor into multiple heads.
        combine_heads(x): Combines the multiple heads back into a single tensor.
        call(x, mask, training=False): Computes the multi-head attention output given the input tensor and attention mask.
    """
    def __init__(
    self,
    embedding_dim,
    num_heads,
    dropout_rate=0.1):
        super().__init__()
        assert embedding_dim % num_heads == 0
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.dropout_rate = dropout_rate
        self.attention_dropout = tf.keras.layers.Dropout(rate=dropout_rate)


        # Query projection
        self.W_Q = tf.Variable(
            tf.random.normal([embedding_dim, embedding_dim], mean=0.0, stddev=0.02),
            trainable=True,
            name="W_Q"
        )

        # Key projection
        self.W_K = tf.Variable(
            tf.random.normal([embedding_dim, embedding_dim], mean=0.0, stddev=0.02),
            trainable=True,
            name="W_K"
        )

        # Value projection
        self.W_V = tf.Variable(
            tf.random.normal([embedding_dim, embedding_dim], mean=0.0, stddev=0.02),
            trainable=True,
            name="W_V"
        )

        # Output projection
        self.W_O = tf.Variable(
            tf.random.normal([embedding_dim, embedding_dim], mean=0.0, stddev=0.02),
            trainable=True,
            name="W_O"
        )

    # Apply attention mask
    def apply_attention_mask(self, scores, mask):
        # print("Scores shape:", scores.shape)
        # print("Mask shape:", mask.shape)
        # print("mask" , mask)
        negative_inf = tf.constant(
            float("-inf"),
            dtype=scores.dtype
        )
        masked_scores = tf.where(
            mask,
            scores,
            negative_inf
        )
        return masked_scores

    def softmax(self, x):
        max_x = tf.reduce_max(
            x,
            axis=-1,
            keepdims=True
        )
        exp_x = tf.exp(x - max_x)
        sum_exp = tf.reduce_sum(
            exp_x,
            axis=-1,
            keepdims=True
        )
        return exp_x / sum_exp

    def scaled_dot_product_attention(self, Q, K, V, mask=None, attention_dropout=None, training=False):
        matmul_qk = tf.matmul(Q, K, transpose_b=True)  # (B, H, T, T)

        # Scale matmul_qk
        dk = tf.cast(tf.shape(K)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)

        # Add the mask to the scaled tensor.
        if mask is not None:
            scaled_attention_logits = self.apply_attention_mask(scaled_attention_logits, mask)

        # Softmax is normalized on the last axis (T) so that the scores add up to 1.
        attention_weights = self.softmax(scaled_attention_logits)  # (B, H, TQ, TK)

        # Apply dropout to attention weights if specified
        if attention_dropout is not None and training:
            attention_weights = attention_dropout(attention_weights)

        output = tf.matmul(attention_weights, V)  # (B, H, TQ, depth_v)

        return output, attention_weights


    def split_heads(self, x):
        batch_size = tf.shape(x)[0]
        seq_length = tf.shape(x)[1]

        # Reshape to (B, T, H, D)
        x = tf.reshape(x, (batch_size, seq_length, self.num_heads, self.head_dim))

        # Transpose to (B, H, T, D)
        return tf.transpose(x, perm=[0, 2, 1, 3])


    def combine_heads(self, x):
        # Transpose to (B, T, H, D)
        x = tf.transpose(x, perm=[0, 2, 1, 3])

        batch_size = tf.shape(x)[0]
        seq_length = tf.shape(x)[1]

        # Reshape to (B, T, H*D)
        return tf.reshape(x, (batch_size, seq_length, self.embedding_dim))
    

    def __call__(self, x, mask=None, training=False):
        # Project inputs
        Q = tf.matmul(x, self.W_Q)
        K = tf.matmul(x, self.W_K)
        V = tf.matmul(x, self.W_V)

        # Reshape for multi-head attention
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # Apply attention
        if mask != None:
            mask = tf.expand_dims(mask, axis=1)  # Expand mask for multi-head attention
        output, attention_weights = self.scaled_dot_product_attention(
            Q, K, V, mask, self.attention_dropout, training
        )

        # Reshape output
        output = self.combine_heads(output)

        # Apply output projection
        output = tf.matmul(output, self.W_O)

        return output, attention_weights

if __name__ == "__main__":
    embedding_dim = 64
    num_heads = 8
    dropout_rate = 0.1

    attention_layer = MultiHeadAttention(embedding_dim, num_heads, dropout_rate)

    # Example input: batch of sequences with embedding dimension
    x = tf.random.normal([2, 10, embedding_dim])  # (batch_size, seq_length, embedding_dim)
    positions = tf.range(10)
    query_positions = positions[:, tf.newaxis]
    key_positions = positions[tf.newaxis, :]
    mask = key_positions <= query_positions
    mask = mask[tf.newaxis, :, :] # (batch_size, 1, seq_length)

    output, attention_weights = attention_layer(x, mask)

    print("Output shape:", output.shape)  # Should be (batch_size, seq_length, embedding_dim)
    print("Attention weights shape:", attention_weights.shape)  # Should be (batch_size, num_heads, seq_length, seq_length)