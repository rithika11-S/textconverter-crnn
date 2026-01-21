from datasets import load_dataset

dataset = load_dataset("Teklia/IAM-line")

print(dataset)
print(dataset["train"][0])
