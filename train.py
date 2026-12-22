from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
import torch

loader = get_loader(get_datasets()["train"], shuffle=True)

#print(f"Długość loadera: {len(loader)}")

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
model.to("mps")
optymalizator = torch.optim.AdamW(model.parameters(), lr=2e-5)


paczka = next(iter(loader))
paczka.to("mps")

rozpakowanie = model(**paczka)

#print("logits:", rozpakowanie.logits)
print("loss:", rozpakowanie.loss)
#print("shape:", rozpakowanie.logits.shape)

optymalizator.zero_grad()
rozpakowanie.loss.backward()
optymalizator.step()

rozpakowanie2 = model(**paczka)
print("loss po kroku optymalizacji:", rozpakowanie2.loss
      )
