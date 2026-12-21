# import tensorflow as tf
import pandas as pd
from tokenizer.tokenizer import Tokenizer
import tensorflow as tf

data=pd.read_csv("MAIN/data/Input.csv")

corpus= data["text"].tolist()

tokenizer = Tokenizer()
tokenizer.build_vocab(corpus)

def genrate_sentance():
    sequences = [tokenizer.encode(text) for text in corpus]
    return sequences

def get_dataset():
    X, Y =[], []
    for sequence in genrate_sentance():
        if len(sequence) < 2:
            continue
        input_sequence = sequence[:-1]
        target_sequence = sequence[1:]

        X.append(input_sequence)
        Y.append(target_sequence)

    
    X_padded = tokenizer.pad_sequences(X)
    Y_padded = tokenizer.pad_sequences(Y)

    X_train = tf.constant(X_padded, dtype=tf.int32)
    Y_train = tf.constant(Y_padded, dtype=tf.int32)

    # print("Input shape:", X_train.shape)
    # print("Target shape:", Y_train.shape)
    # print(X_padded[0])
    return X_train, Y_train, tokenizer




    

