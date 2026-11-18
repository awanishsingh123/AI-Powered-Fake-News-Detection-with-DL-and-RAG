# Climate Article Prompt Generation for FLAN-T5 Fine-Tuning
# This script prepares training data for fine-tuning FLAN-T5 on climate misinformation classification.

import pandas as pd
from sentence_transformers import SentenceTransformer, util
from nltk.tokenize import sent_tokenize
import json
import numpy as np

# Load dataset containing climate-related articles and labels (0 = Real News, 1 = Misinformation)
df = pd.read_csv("climate_articles.csv").sample(n=100, random_state=42).reset_index(drop=True)

# Print number of "Real News" articles (i.e., where label == 0)
print(np.where(df['label'] == 0, 1, 0).sum())

# Load pre-trained Sentence-BERT model for context retrieval
retrieval_model = SentenceTransformer('multi-qa-MiniLM-L6-cos-v1')

# Load the climate knowledge base and encode each fact into an embedding
kb = pd.read_csv("know_base_new.csv", sep=";")
kb_facts = list(kb['fact'])
kb_embeddings = retrieval_model.encode(kb_facts, convert_to_tensor=True)


def retrieve_context(article_text, k=7, threshold=0.6):
    """
    Retrieves top-k relevant facts from the knowledge base based on semantic similarity.

    Parameters:
    - article_text: str, full article content
    - k: int, number of most relevant facts to retrieve
    - threshold: float, minimum similarity score to consider a fact relevant

    Returns:
    - context: str, concatenated top-k factual statements
    """
    sentences = sent_tokenize(article_text)
    all_scores = []

    for sentence in sentences:
        if not sentence.strip():
            continue

        # Compute embedding and cosine similarity with all facts
        sent_embedding = retrieval_model.encode(sentence.strip(), convert_to_tensor=True)
        cosine_scores = util.pytorch_cos_sim(sent_embedding, kb_embeddings)[0]

        for idx, score in enumerate(cosine_scores):
            if score.item() >= threshold:
                all_scores.append((score.item(), kb_facts[idx]))

    # Sort by similarity score and keep top-k unique facts
    sorted_facts = sorted(all_scores, key=lambda x: x[0], reverse=True)
    important_facts = set(fact for _, fact in sorted_facts[:k])
    return "\n".join(important_facts)


def format_prompt(text, context):
    """
    Formats the prompt used for training the FLAN-T5 model.

    Parameters:
    - text: str, article body
    - context: str, retrieved factual context

    Returns:
    - str: complete prompt for classification
    """
    return f"""Given the following context and article, classify the article as either "Real News" or "Misinformation".

Context:
{context}

Article:
{text}

Answer:"""


# Prepare training examples for fine-tuning
examples = []

for idx, row in df.iterrows():
    print(idx)
    text = row['text']
    label = row['label']  # Expected to be 0 or 1
    print(label)

    # Retrieve relevant context and format prompt
    context = retrieve_context(text)
    prompt = format_prompt(text, context)
    output = "Real News" if label == 0 else "Misinformation"

    # Append example to the training dataset
    examples.append({"input": prompt, "output": output})

# Save fine-tuning dataset in JSONL format
with open("flan_t5_finetune_dataset.jsonl", "w", encoding="utf-8") as f:
    for ex in examples:
        f.write(json.dumps(ex) + "\n")
