from datasets import load_dataset

# Load dataset
dataset = load_dataset("Teklia/IAM-line")

# Build vocab (same as vocab.py)
texts = [s["text"].lower() for s in dataset["train"]]
chars = ["<blank>"] + sorted(set("".join(texts)))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}

# Take one sample sentence
sample_text = dataset["train"][0]["text"].lower()

# Encode
encoded = [char_to_idx[c] for c in sample_text]

print("Original text:")
print(sample_text)

print("\nEncoded sequence:")
print(encoded)

# Decode back (sanity check)
decoded = "".join(idx_to_char[i] for i in encoded)
print("\nDecoded back:")
print(decoded)
