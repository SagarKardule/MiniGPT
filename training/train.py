import tensorflow as tf
from models.minigpt import MiniGPT
from training.dataset import get_dataset
from training.loss import compute_loss, compute_accuracy

tf.random.set_seed(42)

X_train, Y_train, tokenizer = get_dataset()
print("X Train Shape", X_train.shape)
print("Y Train Shape", Y_train.shape)

Vocab_size=tokenizer.vocab_size
context_length=tf.shape(X_train)[-1]
embedding_dim =128
num_heads=8
num_layers = 4
expansion = 4
PAD_token=tokenizer.PAD_ID
print("Vocab size: ", Vocab_size)
print("Context len: ", context_length)

# Create causal mask
def create_causal_mask(T):
    positions = tf.range(T)
    query_positions = positions[:, tf.newaxis]
    key_positions = positions[tf.newaxis, :]
    return key_positions <= query_positions


# Create padding mask
def create_padding_mask(input_ids):
    mask = input_ids != PAD_token
    return mask[:, tf.newaxis, :]


# Combine both masks
def create_attention_mask(input_ids):
    T = tf.shape(input_ids)[1]
    causal_mask = create_causal_mask(T)
    print("Causal mask:", causal_mask.shape)
    padding_mask = create_padding_mask(input_ids)
    print("Padding mask:", padding_mask.shape)
    combined_mask = tf.logical_and(
        causal_mask,
        padding_mask
    )
    return combined_mask


model = MiniGPT(Vocab_size,context_length,embedding_dim, num_heads, num_layers)
print(model.embedding_layer.embedding_matrix.shape)
# exit()

optimizer = tf.keras.optimizers.Adam(
    learning_rate=0.001,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-8
)

checkpoint = tf.train.Checkpoint(model=model)


@tf.function
def train_step(X, Y, mask):
    with tf.GradientTape() as tape:

        # Forward pass
        logits = model(X, mask=mask, training=True)

        # Calculate loss
        loss = compute_loss(Y, logits, PAD_token)

    # Backpropagation
    variables = model.trainable_variables

    gradients = tape.gradient(
        loss,
        variables
    )

    # Gradient clipping
    gradients, grad_norm = tf.clip_by_global_norm(
        gradients,
        clip_norm=1.0
    )

    # Update weights
    optimizer.apply_gradients(
        zip(gradients, variables)
    )

    # Accuracy
    accuracy = compute_accuracy(
        Y,
        logits,
        PAD_token
    )

    return loss, accuracy, grad_norm



epochs = 300

Batch_size=12
steps=int(len(X_train)/Batch_size)

loss_history = []
accuracy_history = []

for epoch in range(epochs):
    epoch_losses = []
    epoch_accuracies = []

    for i in range(steps):

        start = i * Batch_size
        end = start + Batch_size

        x_batch = X_train[start:end]
        y_batch = Y_train[start:end]

        mask = create_attention_mask(x_batch)

        loss, accuracy, grad_norm = train_step(
            x_batch,
            y_batch,
            mask
        )

        epoch_losses.append(loss)
        epoch_accuracies.append(accuracy)

    # Calculate epoch metrics using TensorFlow
    epoch_loss = tf.reduce_mean(tf.stack(epoch_losses))
    epoch_accuracy = tf.reduce_mean(tf.stack(epoch_accuracies))

    loss_history.append(epoch_loss.numpy())
    accuracy_history.append(epoch_accuracy.numpy())

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {epoch_loss.numpy():.4f} | "
        f"Accuracy: {epoch_accuracy.numpy():.4f}"
    )
    # print(loss_history, accuracy_history)

    if epoch % 25 == 0 or epoch == epochs - 1:

        print(
            f"Epoch {epoch + 1:4d}/{epochs} | "
            f"Loss: {epoch_loss.numpy():.5f} | "
            f"Accuracy: {epoch_accuracy.numpy() * 100:.2f}% | "
            f"PPL: {tf.exp(epoch_loss).numpy():.3f} | "
        )


print(model.embedding_layer.embedding_matrix.shape)
checkpoint.write("saved_models/minigpt_weights")
tokenizer.save_tokenizer("saved_models/tokenizer.json")