from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
import torch
from benchmark import trafnosc


zbiory = get_datasets()
dane = zbiory["train"]
loader = get_loader(dane, shuffle=True)
loader_dev = get_loader(zbiory["dev"], shuffle=False)


model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
model.to("mps")
optymalizator = torch.optim.AdamW(model.parameters(), lr=2e-5)

najelpsza_trafnosc = 0

for epoka in range(2):
    print("epoka:", epoka)
    model.train()

   
    for numer, paczka in enumerate(loader):
        paczka.to("mps")
        rozpakowanie = model(**paczka)
        
        if numer % 100 == 0:
            print(numer, "loss:", rozpakowanie.loss.item())
        optymalizator.zero_grad()
        rozpakowanie.loss.backward()
        optymalizator.step()

    wynik = trafnosc(model, loader_dev)
    print(" trafność:", wynik)
    if wynik > najelpsza_trafnosc:
        najelpsza_trafnosc = wynik
        torch.save(model.state_dict(), "model.pt")
        print("zapisano model z trafnością:", najelpsza_trafnosc)
       
