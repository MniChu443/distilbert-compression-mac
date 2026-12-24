import torch
from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
import os 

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

if __name__ == "__main__":
            
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    wagi = torch.load("model.pt", map_location="cpu")

    print("liczba parametrów:", liczba_parametrow(model))
    print("rozmiar modelu:", rozmiar_mb("model.pt"), "MB")

    model.load_state_dict(wagi)
    zbiory = get_datasets()
    loader_val = get_loader(zbiory["validation"], shuffle=False)

    print("trafność:", trafnosc(model, loader_val))