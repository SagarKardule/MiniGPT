import tensorflow as tf

from models.embeddings import EmbeddingLayer
from models.transformer_block import LayerNorm, TransformerBlock

class TransformerBackbone(tf.Module):
    
    def __init__(self,embedding_dim,num_heads,num_layers,expansion=4,dropout_rate=0.1):
        super(TransformerBackbone,self).__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.expansion = expansion
        self.dropout_rate = dropout_rate

        self.embedding_dropout = tf.keras.layers.Dropout(dropout_rate)

        self.blocks = [TransformerBlock(embedding_dim,num_heads,expansion,dropout_rate) for _ in range(num_layers)]

        self.final_layer_norm = LayerNorm(embedding_dim)


    def __call__(self, x , mask, training=False):
        x = self.embedding_dropout(x, training=training)

        for block in self.blocks:
            x = block(x, mask, training=training)

        x = self.final_layer_norm(x)

        return x


class MiniGPT(tf.Module):
    def __init__(self, vocab_size, context_length, embedding_dim, num_heads, num_layers, expansion=4, dropout_rate=0.1):
        super(MiniGPT,self).__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.expansion = expansion
        self.dropout_rate = dropout_rate

        # Embedding layer
        self.embedding_layer = EmbeddingLayer(vocab_size, context_length, embedding_dim)


        # Transformer backbone
        self.transformer_backbone = TransformerBackbone(embedding_dim,num_heads,num_layers,expansion,dropout_rate)


    def __call__(self, x , mask=None , training=False):
        # Get token embeddings and add positional encoding
        x = self.embedding_layer(x)

        # Pass through the transformer backbone
        x = self.transformer_backbone(x , mask , training=training)

        # Project to vocabulary size for logits
        logits = tf.matmul(x, self.embedding_layer.embedding_matrix, transpose_b=True)

        return logits
    



if __name__ == "__main__":
    embedding_dim = 64
    num_heads = 8
    ff_dim_multiplier = 4
    dropout_rate = 0.1
    vocab_size=100


    model=MiniGPT(vocab_size, 10, embedding_dim, num_heads, 2)

    # Example input: batch of sequences with embedding dimension
    inputs = tf.ones((2, 10), dtype=tf.int32)  # (batch_size, sequence_length)
    mask  = tf.ones((2, 10, 10), dtype=tf.bool)  # Example mask
    # mask = tf.ones((2, 10, 10))  # Example mask
    logits=model(inputs, mask)
    print("Logits:", logits.shape)
    