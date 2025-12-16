from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

model = AutoModelForSequenceClassification.from_pretrained("bert_classifier_final")
tokenizer = AutoTokenizer.from_pretrained("bert_classifier_final")

text = "Ich brauche Hilfe bei meinem Login. "
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=64)

outputs = model(**inputs)
logits = outputs.logits
prediction = torch.argmax(logits).item()
print("Predicted label:", prediction)