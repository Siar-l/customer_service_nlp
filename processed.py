from transformers import AutoTokenizer
import json

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

with open("C:\\Users\\Faraz\\OneDrive\\Desktop\\Customer-Service-nlp\\customer_message.json") as f:
    raw = json.load(f)
processed = []
label_map = {
    "Bestellung": 0,
    "Beschwerde": 1,
    "Service": 2,
    "Technisch": 3
}

for item in raw:
    encoded = tokenizer(
        item["text"],
        padding="max_length",
        truncation=True,
        max_length=64)
    processed.append({
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "label": label_map[item["category"]]})
with open("classifier_dataset.json", "w") as f:
    json.dump(processed, f, indent=2)
print("Fertig! Datei gespeichert unter classifier_dataset.json")