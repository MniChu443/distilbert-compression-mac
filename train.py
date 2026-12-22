from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader

loader = get_loader(get_datasets()["train"], shuffle=True)

print(f"Długość loadera: {len(loader)}")

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
model.to("mps")

paczka = next(iter(loader))
paczka.to("mps")

rozpakowanie = model(**paczka)

print("logits:", rozpakowanie.logits)
print("loss:", rozpakowanie.loss)
print("shape:", rozpakowanie.logits.shape)
