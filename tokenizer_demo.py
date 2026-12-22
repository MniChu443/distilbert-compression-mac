from datasets import load_dataset
from transformers import AutoTokenizer

ds = load_dataset("nyu-mll/glue", "sst2")
przyklady = [ds["train"][0], ds["train"][1], ds["train"][2]]
print(przyklady)
print(ds["test"][0])

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
wynik = tokenizer(ds["train"][1]["sentence"])
print(wynik["input_ids"])
print(tokenizer.convert_ids_to_tokens(wynik["input_ids"]))



zdania = [p["sentence"] for p in przyklady]
paczka = tokenizer(zdania, padding=True, truncation=True, max_length=64, return_tensors="pt")
print(paczka["input_ids"].shape)
print(paczka["input_ids"])
print(paczka["attention_mask"])