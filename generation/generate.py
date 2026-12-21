import tensorflow as tf
from tokenizer.tokenizer import Tokenizer
from models.minigpt import MiniGPT


tokenizer=Tokenizer()
tokenizer.load_tokenizer("saved_models/tokenizer.json")

Vocab_size=tokenizer.vocab_size
context_length=tokenizer.context_length
embedding_dim =128
num_heads=8
num_layers = 4
expansion = 4
PAD_token=tokenizer.PAD_ID

print("Vocab size: ", Vocab_size)
print("Context len: ", context_length)

model = MiniGPT(tokenizer.vocab_size, context_length, embedding_dim, num_heads, num_layers)


checkpoint = tf.train.Checkpoint(model=model)

checkpoint.restore(
    "saved_models/minigpt_weights"
).expect_partial()



def generate(
    model,
    prompt,
    max_new_tokens=50,
    temperature=1.0,
    top_k=None
):
    
    if temperature < 0:
        raise ValueError("Temperature must be non-negative")

    token_ids = tokenizer.encode(prompt)

    if not token_ids:
        raise ValueError("Enter a non-empty prompt")

    for _ in range(max_new_tokens):

        # Restrict input to context length
        context = token_ids[-model.context_length:]

        input_ids = tf.constant(
            [context],
            dtype=tf.int32
        )

        # Forward pass
        logits = model(
            input_ids,
            training=False
        )

        # Only last token prediction
        logits = logits[0, -1, :]

        # Prevent PAD generation
        logits = tf.where(
            tf.range(model.vocab_size) == tokenizer.PAD_ID,
            tf.constant(float("-inf"), logits.dtype),
            logits
        )

        # Greedy decoding
        if temperature == 0:

            next_token = tf.argmax(
                logits,
                output_type=tf.int32
            )

        else:

            # Temperature scaling
            logits = logits / temperature

            # Optional top-k sampling
            if top_k is not None:

                if top_k < 1:
                    raise ValueError("top_k must be positive")

                k = min(top_k, model.vocab_size - 1)

                values, indices = tf.math.top_k(
                    logits,
                    k=k
                )

                sample = tf.random.categorical(
                    values[tf.newaxis, :],
                    num_samples=1
                )

                next_token = tf.gather(
                    indices,
                    sample[0, 0]
                )

            else:

                sample = tf.random.categorical(
                    logits[tf.newaxis, :],
                    num_samples=1
                )

                next_token = sample[0, 0]

        token_ids.append(int(next_token.numpy()))

    return tokenizer.decode(token_ids)



while True:
    prompt = str(input("User: "))
    if str=="break":
        break

    print("\nBot: ",
        generate(
            model,
            prompt,
            max_new_tokens=50,
            temperature=0.2
        )
    )
    print("\n\n")