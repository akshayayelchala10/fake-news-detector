import pandas as pd

# Load datasets
fake_df = pd.read_csv("data/Fake.csv")
true_df = pd.read_csv("data/True.csv")

# Add labels
fake_df["label"] = 0   # Fake news
true_df["label"] = 1   # Real news

# Combine datasets
df = pd.concat([fake_df, true_df], axis=0)

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns)
print("\nFirst 5 rows:")
print(df.head())

# Combine title and text into one column
df["content"] = df["title"] + " " + df["text"]

# Keep only necessary columns
df = df[["content", "label"]]

print("\nUpdated columns:")
print(df.columns)
print("\nSample content:")
print(df["content"].iloc[0][:300])  # print first 300 characters
from sklearn.model_selection import train_test_split

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df["content"],
    df["label"],
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
from transformers import DistilBertTokenizer

# Load tokenizer
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# Tokenize one sample to see how it works
sample_text = X_train.iloc[0]

encoded_sample = tokenizer(
    sample_text,
    padding="max_length",
    truncation=True,
    max_length=256,
    return_tensors="pt"
)

print("\nTokenized sample keys:")
print(encoded_sample.keys())
# Tokenize full training data
train_encodings = tokenizer(
    list(X_train),
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt"
)

# Tokenize full testing data
test_encodings = tokenizer(
    list(X_test),
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt"
)

print("\nTraining input shape:", train_encodings["input_ids"].shape)
print("Testing input shape:", test_encodings["input_ids"].shape)
print("\nInput IDs shape:")
print(encoded_sample["input_ids"].shape)
import torch
from torch.utils.data import Dataset

class FakeNewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels.iloc[idx])
        return item

    def __len__(self):
        return len(self.labels)

# Create dataset objects
train_dataset = FakeNewsDataset(train_encodings, y_train.reset_index(drop=True))
test_dataset = FakeNewsDataset(test_encodings, y_test.reset_index(drop=True))

print("\nTrain dataset size:", len(train_dataset))
print("Test dataset size:", len(test_dataset))
from transformers import DistilBertForSequenceClassification
from torch.utils.data import DataLoader

# Load model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

print("\nModel loaded successfully.")
print("Number of training batches:", len(train_loader))
import torch

# Use GPU if available
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model.to(device)

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

# Training loop
epochs = 1  # keep 1 for now

model.train()

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    
    total_loss = 0

    for batch_idx, batch in enumerate(train_loader):
        # Move data to device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        total_loss += loss.item()

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Print progress every 100 batches
        if batch_idx % 100 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    print(f"\nAverage Loss: {avg_loss:.4f}")
from sklearn.metrics import accuracy_score

model.eval()

predictions = []
true_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        preds = torch.argmax(logits, dim=1)

        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

# Calculate accuracy
accuracy = accuracy_score(true_labels, predictions)

print("\nTest Accuracy:", accuracy)