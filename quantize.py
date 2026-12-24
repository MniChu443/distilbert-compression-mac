import torch
from transformers import AutoModelForSequenceClassification
from data import get_datasets, get_loader
from benchmark import trafnosc,czas_ms, rozmiar_mb

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
wagi = torch.load("model.pt", map_location="cpu")

model.load_state_dict(wagi)
model.eval()

torch.backends.quantized.engine = "qnnpack"
model_int8 = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

print(model.classifier)
print(model_int8.classifier)

torch.save(model_int8.state_dict(), "model_int8.pt")
rozmiar = rozmiar_mb("model_int8.pt")
print("rozmiar modelu int8:", rozmiar, "MB")

zbiory = get_datasets()
loader_val = get_loader(zbiory["validation"], shuffle=False)

print("trafność modelu fp32:", trafnosc(model, loader_val))
print("trafność modelu int8:", trafnosc(model_int8, loader_val))

jedno = zbiory["validation"].select(range(1))
loader_jedno = get_loader(jedno, shuffle=False)
paczka = next(iter(loader_jedno))
print("czas ms modelu fp32:", czas_ms(model, paczka))
print("czas ms modelu int8:", czas_ms(model_int8, paczka))