import torch
from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
import os 
import time
import statistics

def trafnosc(model, loader):
    model.eval()
    poprawne = 0
    with torch.no_grad():
        for paczka in loader:
            paczka.to(model.device)
            odpowiedzi = model(**paczka).logits.argmax(dim=1)
            poprawne += (odpowiedzi == paczka["labels"]).sum().item()
    return poprawne / len(loader.dataset)

def liczba_parametrow(model):
    suma = 0
    for param in model.parameters():
        suma += param.numel()
    return suma

def rozmiar_mb(sciezka):
    return os.path.getsize(sciezka) / 1000000

def czas_ms(model, paczka):
    model.eval()
    czas = []
    with torch.no_grad():
        for _ in range(110):
            start  = time.perf_counter()
            model(**paczka)
            koniec = time.perf_counter()
            czas.append((koniec - start) * 1000)
        return statistics.median(czas[10:])
    
if __name__ == "__main__":
            
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    wagi = torch.load("model.pt", map_location="cpu")

    print("liczba parametrów:", liczba_parametrow(model))
    print("rozmiar modelu:", rozmiar_mb("model.pt"), "MB")

    model.load_state_dict(wagi)
    zbiory = get_datasets()
    loader_val = get_loader(zbiory["validation"], shuffle=False)

    print("trafność:", trafnosc(model, loader_val))

    jedno = zbiory["validation"].select(range(1))
    loader_jedno = get_loader(jedno, shuffle=False)
    paczka = next(iter(loader_jedno))
    print("czas ms:", czas_ms(model, paczka))