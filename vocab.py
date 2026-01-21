from datasets import load_dataset

# Load sentence dataset
dataset = load_dataset("Teklia/IAM-line")

# Collect all text
texts = [sample["text"].lower() for sample in dataset["train"]]

# Build character set
chars = sorted(set("".join(texts)))

# Add CTC blank token
chars = ["<blank>"] + chars

char_to_idx = {c: i for i, c in enumerate(chars)}

print("Total characters:", len(chars))
print("Characters:", chars)
