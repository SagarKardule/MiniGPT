import tensorflow as tf

class EmbeddingLayer(tf.Module):
    """
    A simple embedding layer that combines token embeddings and positional embeddings.
    
    Attributes:
        vocab_size (int): Size of the vocabulary.
        context_length (int): Max Length of the context or sentence.
        embedding_dim (int): Dimension of the embeddings.
        
        Methods:
            __init__(self, vocab_size, context_length, embedding_dim): Initializes the embedding layer.

            get_token_embedding(self, token_id): Gets the embedding for a given token ID.

            get_positional_embedding(self, token_ids): Gets the positional embeddings for a batch of token IDs.

            __call__(self, x): Computes the combined embeddings for a batch of token IDs.
        
        """
    def __init__(self, vocab_size, context_length, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embedding_dim = embedding_dim
        self.embedding_matrix = tf.Variable(
            tf.random.normal([vocab_size, embedding_dim], mean=0.0,stddev=0.02), trainable=True, name="embedding_matrix"
        )
        self.positional_matrix = tf.Variable(
            tf.random.normal([context_length, embedding_dim], mean=0.0,stddev=0.02), trainable=True, name="positional_matrix"
        )

    def get_token_embedding(self, token_id):
        return tf.gather(self.embedding_matrix, token_id)

    def get_positional_embedding(self, token_ids):
        position = tf.range(tf.shape(token_ids)[-1])
        return tf.gather(self.positional_matrix, position)

    def __call__(self, x):
        token_embeddings = self.get_token_embedding(x)
        positional_embeddings = self.get_positional_embedding(x)
        return token_embeddings + positional_embeddings


if __name__ == "__main__":
    vocab_size = 10000
    context_length = 50
    embedding_dim = 128

    embedding_layer = EmbeddingLayer(vocab_size, context_length, embedding_dim)

    # Example input: batch of token IDs
    token_ids = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.int32)
    embeddings = embedding_layer(token_ids)

    print("Embeddings shape:", embeddings.shape)  # Should be (batch_size, sequence_length, embedding_dim)