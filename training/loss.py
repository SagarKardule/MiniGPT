import tensorflow as tf

def compute_loss(targets, logits, PAD_ID):

    # Per-token cross entropy
    loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=targets,
        logits=logits
    )

    # Ignore padding
    mask = tf.cast(
        targets != PAD_ID,
        tf.float32
    )

    loss = loss * mask

    return tf.math.divide_no_nan(
        tf.reduce_sum(loss),
        tf.reduce_sum(mask)
    )


def compute_accuracy(targets, logits, PAD_ID):

    predictions = tf.argmax(
        logits,
        axis=-1,
        output_type=tf.int32
    )

    mask = targets != PAD_ID

    correct = tf.logical_and(
        predictions == targets,
        mask
    )

    return tf.math.divide_no_nan(
        tf.reduce_sum(tf.cast(correct, tf.float32)),
        tf.reduce_sum(tf.cast(mask, tf.float32))
    )