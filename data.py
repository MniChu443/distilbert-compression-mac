from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")


def tokenize(batch):
    # Na etapie tokenizacji nie znamy jeszcze najdłuższego zdania w paczce,
    # więc zerami dopełnia dopiero DataCollatorWithPadding w get_loader.
    return tokenizer(batch["sentence"], truncation=True, max_length=64, return_token_type_ids=False)


def get_datasets():
    ds = load_dataset("nyu-mll/glue", "sst2")
    podzial = ds["train"].train_test_split(test_size=2000, seed=42)
    ds["train"] = podzial["train"]
    ds["dev"] = podzial["test"]
    return ds.map(tokenize, batched=True, remove_columns=["sentence", "idx"])

def get_loader(dataset, shuffle):
    return DataLoader(dataset, batch_size=32, shuffle=shuffle, collate_fn=DataCollatorWithPadding(tokenizer))

if __name__ == "__main__":
    ds = get_datasets()
    loader = get_loader(ds["train"], shuffle=True)
    print(len(loader))
    for i in range(3):
        paczka = next(iter(loader))
        print(paczka["input_ids"].shape,
               paczka["attention_mask"].shape,
                 paczka["labels"].shape)

    