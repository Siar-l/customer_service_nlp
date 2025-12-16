Customer Service NLP Assistant 
A complete AI-driven customer service assistant combining **BERT** for message classification and **DialoGPT** for response generation.
This project is designed to simulate a real-world customer service AI workflow:  
1**Understand the customer message** (Intent & Category Classification using BERT)  
2 **Generate an appropriate response** (Dialog generation using DialoGPT)

It follows a clean, industry-ready structure and uses HuggingFace Transformers, PyTorch, and standard NLP preprocessing pipelines.


Features

**BERT Classifier**
- Classifies messages into categories:
  - Bestellung (Order)
  - Beschwerde (Complaint)
  - Service
  - Technik (Technical Issue)
- Uses tokenization, attention masks, and sequence classification.


**DialoGPT Chatbot**

- Generates responses to customer messages.
- Trained on custom dialog pairs.
- Learns typical customer service communication patterns.

**Preprocessing Pipeline**
- Converts raw customer messages into model-ready format.
- Tokenization, truncation, padding.
- Label mapping for classification.