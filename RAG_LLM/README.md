# Retrieval Augmented Generation (RAG) utilized for fake news detection

This project fine-tunes a FLAN-T5 language model to classify climate-related articles as either **"Real News"** or **"Misinformation"**. It uses a combination of fact retrieval from a knowledge base and prompt-based supervised training.

---

## Contents
```
  ├── extract_climate_articles.py    # Extracts climate-related articles from the WELFake dataset using keyword filtering
  ├── generate_prompts.py            # Retrieves context from a knowledge base and generates prompts for fine-tuning
  ├── finetune_flan_t5.py            # Fine-tunes [FLAN-T5](https://huggingface.co/google/flan-t5-base) using the prepared prompts
  ├── classify_articles.py           # Classifies new articles using the fine-tuned model
  ├── know_base.csv                  # A CSV file containing factual climate knowledge for semantic retrieval
  └── README.md                      # Readme for RAG LLM
  ```
---

## Dataset

The project uses:
- **[WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)** for misinformation articles
- A manually curated **climate knowledge base** (`know_base.csv`)

---

## Environment Setup

```bash
pip install -r requirements
```

---

## Workflow

### 1. Extract Climate Articles
```bash
python extract_climate_articles.py
```
Filters WELFake for climate-related articles using regex keyword matching.

### 2. Generate Prompt Dataset
```bash
python generate_prompts.py
```
Retrieves relevant facts for each article and builds a prompt for training.

### 3. Fine-tune FLAN-T5
```bash
python finetune_flan_t5.py
```
Fine-tunes FLAN-T5 on the prompt dataset and saves the model.

### 4. Classify New Articles
```bash
python classify_articles.py
```
Uses the fine-tuned model to label unseen articles.

---

## Future Work:

- Growing the knowledge base for better context.
- Utilizing larger model for longer context.
- Investigate different methods of picking most relevant facts.

