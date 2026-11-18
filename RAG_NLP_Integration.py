import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score

print("Loading project files...")

articles = pd.read_csv("RAG_LLM/climate_articles.csv").head(100).reset_index(drop=True)
features = pd.read_csv("NLP_Features/feature_a2.csv")
rag = pd.read_csv("RAG_LLM/feature_final_flan_t5.csv")
model_data = joblib.load("NLP_Features/nlp_fake_news_model.joblib")

if not (len(articles) == len(features) == len(rag) == 100):
    raise ValueError("Expected exactly 100 rows in all files.")

if rag["Index"].tolist() != list(range(1, 101)):
    raise ValueError("RAG indices do not match article order.")

X = features.select_dtypes(include=[np.number]).copy()
X = X.replace([np.inf, -np.inf], np.nan)
X = X.reindex(columns=model_data["feature_columns"])

if X.isna().all(axis=0).any():
    raise ValueError("Some model features are entirely missing.")

nlp_numeric = model_data["model"].predict(X)

nlp_labels = pd.Series(nlp_numeric).map({
    0: "Misinformation",
    1: "Real News"
})

if nlp_labels.isna().any():
    raise ValueError("Unknown NLP prediction.")

rag_labels = rag["Label"].astype(str).str.strip()

allowed = {"Misinformation", "Real News", "Uncertain"}
if not set(rag_labels).issubset(allowed):
    raise ValueError("Unexpected RAG prediction labels.")

agreement = []
final_labels = []

for nlp_label, rag_label in zip(nlp_labels, rag_labels):
    if nlp_label == rag_label:
        agreement.append("Agree")
        final_labels.append(nlp_label)
    else:
        agreement.append("Disagree")
        final_labels.append("Needs Review")

result = pd.DataFrame({
    "Article_Index": range(1, 101),
    "Original_Label": articles["label"].map({
        0: "Misinformation",
        1: "Real News"
    }),
    "NLP_Prediction": nlp_labels,
    "RAG_Prediction": rag_labels,
    "Agreement": agreement,
    "Final_Prediction": final_labels
})

result.to_csv("final_predictions.csv", index=False)

print("\n========== INTEGRATION RESULTS ==========")
print("Total articles:", len(result))
print("\nNLP predictions:")
print(result["NLP_Prediction"].value_counts())
print("\nRAG predictions:")
print(result["RAG_Prediction"].value_counts())
print("\nAgreement:")
print(result["Agreement"].value_counts())
print("\nFinal predictions:")
print(result["Final_Prediction"].value_counts())

evaluated = result[result["Final_Prediction"] != "Needs Review"]

print("\nConsensus coverage:", len(evaluated), "/", len(result))

if len(evaluated):
    print("Exploratory consensus accuracy:",
          accuracy_score(evaluated["Original_Label"],
                         evaluated["Final_Prediction"]))

print("\nSaved: final_predictions.csv")
print("WARNING: NLP model contains Label leakage.")
print("These results are for pipeline testing, not reliable evaluation.")
