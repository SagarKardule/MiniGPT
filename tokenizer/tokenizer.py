import os
import json

class Tokenizer:
    """A simple tokenizer that builds a vocabulary from a given corpus and provides methods to encode and decode text sequences.
    
    Attributes:
        vocab (list): List of unique tokens in the vocabulary.  
        token_to_id (dict): Mapping from tokens to their corresponding IDs.
        id_to_token (dict): Mapping from IDs to their corresponding tokens. 
        
    methods:
        __init__(self): Initializes the tokenizer with empty vocabulary and mappings.
        build_vocab(self, corpus): Builds the vocabulary from a given corpus of text.
        encode(self, text): Encodes a given text into a sequence of token IDs.
        decode(self, token_ids): Decodes a sequence of token IDs into a text string.
        pad_sequences(self, sequences, max_length=None): Pads a list of sequences to the same length.
        """
    def __init__(self):
        self.vocab = []
        self.token_to_id = {}
        self.id_to_token = {}
        self.context_length=0

    def build_vocab(self, corpus):
        tokens = set()
        for text in corpus:
            tokens.update(text.lower().split())

        self.vocab = sorted(tokens)
        self.token_to_id = {token: idx for idx, token in enumerate(self.vocab)} 
        self.id_to_token = {idx: token for idx, token in enumerate(self.vocab)}
        self.PAD_ID = len(self.vocab)  # Assign PAD_ID as the next available index
        self.token_to_id["<PAD>"] = self.PAD_ID
        self.id_to_token[self.PAD_ID] = "<PAD>"
        self.vocab_size = len(self.vocab)  + 1


    def save_tokenizer(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "word_to_id": self.token_to_id,
            "id_to_word": self.id_to_token,
            "context_len": self.context_length
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

        print(f"Tokenizer saved at {path}")


    def load_tokenizer(self, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.token_to_id = data["word_to_id"]
        self.id_to_token = {
            int(k): v for k, v in data["id_to_word"].items()
        }
        self.context_length=data["context_len"]

        self.vocab_size = len(self.id_to_token)
        self.PAD_ID=self.token_to_id["<PAD>"]

        print(f"Tokenizer loaded from {path}")


    def encode(self, text):
        tokens = []
        for token in text.lower().split():
            if token in self.token_to_id:
                tokens.append(self.token_to_id[token])
        return tokens

    def decode(self, token_ids):
        string_tokens = []
        for token_id in token_ids:
            if token_id in self.id_to_token:
                string_tokens.append(self.id_to_token[token_id])
        return ' '.join(string_tokens)


    def pad_sequences(self, sequences, max_length=None):
        if max_length is None:
            max_length = max(len(seq) for seq in sequences)
        self.context_length=max_length

        padded_sequences = []
        for seq in sequences:
            padded_seq = seq + [self.PAD_ID] * (max_length - len(seq))
            padded_sequences.append(padded_seq)

        return padded_sequences


if __name__ == "__main__":
    corpus = [
        "Hello world",
        "This is a test",
        "Tokenizer example"
    ]

    tokenizer = Tokenizer()
    tokenizer.build_vocab(corpus)

    print("Vocabulary:", tokenizer.vocab)
    print("Token to ID mapping:", tokenizer.token_to_id)
    print("ID to Token mapping:", tokenizer.id_to_token)

    text = "Hello world"
    encoded = tokenizer.encode(text)
    print(f"Encoded '{text}':", encoded)

    decoded = tokenizer.decode(encoded)
    print(f"Decoded {encoded}:", decoded)

    sequences = [tokenizer.encode(text) for text in corpus]
    padded_sequences = tokenizer.pad_sequences(sequences)
    print("Padded sequences:", padded_sequences)