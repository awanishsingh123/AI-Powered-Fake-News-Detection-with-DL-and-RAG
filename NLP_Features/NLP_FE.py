"""
NLP Feature Extraction Pipeline
"""

import re
import spacy
import textstat
import pandas as pd

from spacytextblob.spacytextblob import SpacyTextBlob
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from spellchecker import SpellChecker
from collections import Counter
from itertools import islice
from sklearn.feature_extraction.text import TfidfVectorizer

# Load NLP model
nlp = spacy.load("en_core_web_sm")
nlp.add_pipe("spacytextblob")

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))
spell = SpellChecker(language="en")


def preprocess(text):
    text = re.sub(r"[^a-zA-Z\s]", "", str(text).lower())
    tokens = word_tokenize(text)
    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]
    return " ".join(tokens)


def name_entity(doc):
    return [(ent.text, ent.label_) for ent in doc.ents]


def freq_name(entities):
    labels = ["ORG", "GPE", "DATE", "PERSON", "CARDINAL",
              "LOC", "QUANTITY", "FAC"]
    counts = {k: 0 for k in labels}

    for _, label in entities:
        if label in counts:
            counts[label] += 1

    counts["CARD"] = counts.pop("CARDINAL")
    return counts


def freq_pos_tagging(doc):
    words = [t for t in doc if not t.is_punct and not t.is_space]
    total = len(words)

    counts = {"NOUN": 0, "VERB": 0, "ADJ": 0}

    for token in words:
        if token.pos_ in counts:
            counts[token.pos_] += 1

    return {
        key: value / total if total else 0
        for key, value in counts.items()
    }


def unique_words_ratio(doc):
    words = [t.text.lower() for t in doc
             if not t.is_punct and not t.is_space]
    return len(set(words)) / len(words) if words else 0


def avg_word_length(doc):
    words = [t.text for t in doc
             if not t.is_punct and not t.is_space]
    return sum(map(len, words)) / len(words) if words else 0


def avg_sentence_len(doc):
    words = [t for t in doc if not t.is_punct and not t.is_space]
    sentences = list(doc.sents)
    return len(words) / len(sentences) if sentences else 0


def total_charss(doc):
    return sum(
        len(t.text) for t in doc
        if not t.is_punct and not t.is_space
    )


def syllables_in_word(word):
    return textstat.syllable_count(word)


def complex_word(doc, min_syllables=3):
    words = [t for t in doc if t.is_alpha]
    return (
        sum(1 for t in words
            if syllables_in_word(t.text) >= min_syllables) / len(words)
        if words else 0
    )


def avg_word_length_syllables(doc):
    words = [t for t in doc if t.is_alpha]
    return (
        sum(syllables_in_word(t.text) for t in words) / len(words)
        if words else 0
    )


def error_analysis(text):
    words = str(text).lower().split()
    clean_words = [
        "".join(c for c in word if c.isalpha())
        for word in words
    ]
    clean_words = [w for w in clean_words if w]

    if not clean_words:
        return 0

    misspelled = spell.unknown(clean_words)
    return len(misspelled) / len(clean_words)


def pos_sequence_features(doc, n=3):
    tags = [
        t.pos_ for t in doc
        if not t.is_punct and not t.is_space
    ]

    ngrams = zip(*(islice(tags, i, None) for i in range(n)))
    counter = Counter(" ".join(gram) for gram in ngrams)

    patterns = [
        "NOUN VERB NOUN",
        "ADJ NOUN VERB",
        "VERB ADJ NOUN"
    ]

    return {
        f"ngram_{p.replace(' ', '_')}": counter.get(p, 0)
        for p in patterns
    }


def extract_features(article):
    title = article.get("Title", "")
    body = article.get("Text", "")

    title = "" if pd.isna(title) else str(title)
    body = "" if pd.isna(body) else str(body)

    text = title + "\n" + body
    doc = nlp(text)

    entities = name_entity(doc)

    return {
        **freq_pos_tagging(doc),
        **freq_name(entities),
        **pos_sequence_features(doc),
        "unique_words_ratio": unique_words_ratio(doc),
        "avg_word_length": avg_word_length(doc),
        "avg_sentence_length": avg_sentence_len(doc),
        "total_chars": total_charss(doc),
        "emotion": doc._.blob.polarity,
        "spelling_error_ratio": error_analysis(text),
        "avg_word_len_syllables": avg_word_length_syllables(doc),
        "complex_word_ratio": complex_word(doc)
    }


# Load dataset
articles = pd.read_csv("../RAG_LLM/climate_articles.csv").head(100)
articles.columns = articles.columns.str.lower()

# Extract linguistic features
rows = []

for i, (_, row) in enumerate(articles.iterrows()):
    print(f"Processing article {i + 1}/{len(articles)}")

    rows.append({
        "Index": i,
        "Label": row["label"],
        **extract_features({
            "Title": row["title"],
            "Text": row["text"]
        })
    })

df = pd.DataFrame(rows)

# Generate TF-IDF features
cleaned_text = articles["text"].fillna("").apply(preprocess)

vectorizer = TfidfVectorizer(max_features=5000)
tf_features = vectorizer.fit_transform(cleaned_text)

tf_df = pd.DataFrame(
    tf_features.toarray(),
    columns=[
        f"tfidf_{word}"
        for word in vectorizer.get_feature_names_out()
    ]
)

# Combine and save
combined_df = pd.concat(
    [df.reset_index(drop=True), tf_df.reset_index(drop=True)],
    axis=1
)

combined_df.to_csv("feature_a.csv", index=False)

print("\nNLP Feature Extraction Completed!")
print("Total articles:", len(combined_df))
print("Total features:", len(combined_df.columns))
