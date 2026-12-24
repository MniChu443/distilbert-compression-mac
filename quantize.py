import torch
from transformers import AutoModelForSequenceClassification


model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
wagi = torch.load("model.pt", map_location="cpu")

model.load_state_dict(wagi)
model.eval()

torch.backends.quantized.engine = "qnnpack"
model_int8 = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

print(model.classifier)
print(model_int8.classifier)