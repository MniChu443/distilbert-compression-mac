from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
import torch

dane =  get_datasets()["train"].select(range(2000))
loader = get_loader(dane, shuffle=True)

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
model.to("mps")
optymalizator = torch.optim.AdamW(model.parameters(), lr=2e-5)

model.train()

for paczka in loader:
    paczka.to("mps")
    rozpakowanie = model(**paczka)
    print("loss:", rozpakowanie.loss)
    optymalizator.zero_grad()
    rozpakowanie.loss.backward()
    optymalizator.step()