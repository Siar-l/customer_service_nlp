from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from datasets import Dataset
import json

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=4
)

with open("classifier_dataset.json") as f:
    processed = json.load(f)

    dataset=Dataset.from_list(processed)

trainingArguments = TrainingArguments(
     output_dir="bert_classifier_output", 
     learning_rate=2e-5,
       per_device_train_batch_size=8,
       num_train_epochs=3,
       logging_steps=10,
       save_strategy="epoch",
    )
trainer = Trainer(
    model=model,
    args=trainingArguments,
    train_dataset=dataset
)

trainer.train()
trainer.save_model("bert_classifier_final")
tokenizer.save_pretrained("bert_classifier_final")
print("Fertig! Modell gespeichert unter bert_classifier_final")