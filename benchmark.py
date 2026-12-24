import torch
from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader

def trafnosc(model, loader):
    model.eval()
    poprawne = 0
    with torch.no_grad():
        for paczka in loader:
            paczka.to(model.device)
            odpowiedzi = model(**paczka).logits.argmax(dim=1)
            poprawne += (odpowiedzi == paczka["labels"]).sum().item()
    return poprawne / len(loader.dataset)

if __name__ == "__main__":
            
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    wagi = torch.load("model.pt", map_location="cpu")

    print(model.load_state_dict(wagi))

    zbiory = get_datasets()
    loader_dev = get_loader(zbiory["dev"], shuffle=False)

    print("trafność:", trafnosc(model, loader_dev))