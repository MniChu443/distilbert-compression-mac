from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
import torch

zbiory = get_datasets()
dane = zbiory["train"].select(range(2000))
loader = get_loader(dane, shuffle=True)
loader_dev = get_loader(zbiory["dev"], shuffle=False)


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

model.eval()
poprawne = 0

with torch.no_grad():
    for paczka in loader_dev:
        paczka.to("mps")
        odpowiedzi = model(**paczka).logits.argmax(dim=1)
        poprawne += (odpowiedzi == paczka["labels"]).sum().item()

print("trafność:", poprawne / len(zbiory["dev"]))

torch.save(model.state_dict(), "model.pt")