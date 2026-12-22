from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
import torch

loader = get_loader(get_datasets()["train"], shuffle=True)

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
model.to("mps")
optymalizator = torch.optim.AdamW(model.parameters(), lr=2e-5)

paczka = next(iter(loader))
paczka.to("mps")
    

for i in range(30):
    rozpakowanie = model(**paczka)
    print(f"loss {i}:", rozpakowanie.loss)
    optymalizator.zero_grad()
    rozpakowanie.loss.backward()
    optymalizator.step()