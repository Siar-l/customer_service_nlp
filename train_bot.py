from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import json

model_name = "microsoft/DialoGpt-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

with open("dialog_pairs.json","r",encoding="utf-8") as f:
    raw_dialogs = json.load(f)

    def encode_dialog(example):
        text = example["input"] + tokenizer.eos_token + example["response"] + tokenizer.eos_token
        encoded = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=128)
        encoded["labels"] = encoded["input_ids"].copy()
        return encoded
    
    dataset = Dataset.from_list(raw_dialogs)
    dataset = dataset.map(encode_dialog)
trainingArguments = TrainingArguments(
     output_dir="models_dialo", 
     learning_rate=5e-5,
       per_device_train_batch_size=2,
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
trainer.save_model("models_dialogo")   
tokenizer.save_pretrained("models_dialogo")

print("\n=====================================================")
print("DailogGPT-Bot erfolgreich trainiert und gespeichert!")
print("=======================================================")