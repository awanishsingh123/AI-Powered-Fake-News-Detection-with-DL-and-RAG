import pandas as pd
import re
from sentence_transformers import SentenceTransformer, util

print("Loading knowledge base...")

kb = pd.read_csv("../RAG_LLM/know_base_new.csv", sep=";")
kb_facts = kb["fact"].dropna().astype(str).tolist()

if not kb_facts:
    raise ValueError("Knowledge base contains no facts!")

print("Loading Sentence Transformer model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Creating knowledge base embeddings...")
kb_embeddings = model.encode(
    kb_facts,
    convert_to_tensor=True,
    show_progress_bar=True
)

def calculate_fact_ratio(text, threshold=0.6):
    if not isinstance(text, str) or not text.strip():
        return 0.0

    sentences = [
        s.strip() for s in re.split(r'[.!?]+', text)
        if s.strip()
    ]

    if not sentences:
        return 0.0

    sentence_embeddings = model.encode(
        sentences,
        convert_to_tensor=True,
        show_progress_bar=False
    )

    similarities = util.cos_sim(
        sentence_embeddings,
        kb_embeddings
    )

    matched_sentences = (
        similarities.max(dim=1).values >= threshold
    ).sum().item()

    return matched_sentences / len(sentences)


print("Loading articles and NLP features...")

articles = pd.read_csv("../RAG_LLM/climate_articles.csv").head(100)
df = pd.read_csv("feature_a.csv")

if len(articles) != len(df):
    raise ValueError(
        f"Row mismatch: articles={len(articles)}, features={len(df)}"
    )

fact_ratios = []

for i, text in enumerate(articles["text"].fillna("")):
    print(f"Processing article {i + 1}/{len(articles)}")
    fact_ratios.append(calculate_fact_ratio(text))

df["Fact_ratio"] = fact_ratios

df.to_csv("feature_a2.csv", index=False)

print("\nFact Ratio Extraction Completed!")
print("Total articles:", len(df))
print("Total features:", len(df.columns))
print("Output: feature_a2.csv")
