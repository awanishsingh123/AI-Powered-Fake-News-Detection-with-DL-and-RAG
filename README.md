# 📰 AI-Powered Fake News Detection using NLP, Machine Learning & RAG

An AI-powered Fake News Detection project combining **Traditional Natural Language Processing (NLP), Machine Learning, and Retrieval-Augmented Generation (RAG)** to analyze news articles and identify potentially misleading information.

This project explores how traditional machine learning approaches and modern LLM-based techniques can be integrated for fake news analysis.

## 🚀 Project Overview

The project consists of two major components:

### 1. NLP & Machine Learning (`NLP_Features`)

This module implements traditional NLP-based fake news detection.

- Text preprocessing and feature extraction.
- Fact-related feature analysis.
- Machine learning classification.
- Logistic Regression and Random Forest approaches.
- Trained NLP classification model stored using Joblib.
- Feature datasets for model development.

### 2. RAG & LLM (`RAG_LLM`)

This module implements a Retrieval-Augmented Generation pipeline.

- Climate-related article extraction.
- Knowledge base creation and processing.
- Context retrieval and prompt generation.
- FLAN-T5 fine-tuning workflow.
- RAG-based article classification.
- Prepared datasets for LLM experiments.

### 3. NLP and RAG Integration

`RAG_NLP_Integration.py` brings the NLP and RAG components together into a combined project workflow.

## ✨ Key Features

- NLP-based feature extraction.
- Machine Learning-based fake news classification.
- Fact-related feature analysis.
- Trained model saved in Joblib format.
- Climate article extraction.
- Knowledge base-based information retrieval.
- RAG and LLM integration.
- FLAN-T5 fine-tuning dataset preparation.
- Final prediction dataset generation.

## 🛠️ Technologies Used

- Python
- Natural Language Processing (NLP)
- Machine Learning
- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- FLAN-T5
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Git and GitHub

## 📂 Project Structure

```text
Fake-news-detection/
│
├── NLP_Features/
│   ├── Extract_WelFake.py
│   ├── Fact_Ratio.py
│   ├── NLP_FE.py
│   ├── NLP_ML.py
│   ├── feature_a.csv
│   ├── feature_a2.csv
│   ├── nlp_fake_news_model.joblib
│   ├── requirements.txt
│   └── README.md
│
├── RAG_LLM/
│   ├── RAG_classify.py
│   ├── extract_climate_articles.py
│   ├── finetune.py
│   ├── generate_prompts.py
│   ├── climate_articles.csv
│   ├── feature_final_flan_t5.csv
│   ├── flan_t5_finetune_dataset.jsonl
│   ├── know_base.csv
│   ├── know_base_new.csv
│   └── README.md
│
├── RAG_NLP_Integration.py
├── final_predictions.csv
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/awanishsingh123/AI-Powered-Fake-News-Detection-with-ML-and-RAG.git
```

### 2. Navigate to the project directory

```bash
cd AI-Powered-Fake-News-Detection-with-ML-and-RAG
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install NLP dependencies

```bash
pip install -r NLP_Features/requirements.txt
```

Additional dependencies may be required for the RAG and LLM modules depending on their configuration.

## ▶️ Main Project Files

| File | Description |
|---|---|
| `Extract_WelFake.py` | Dataset extraction |
| `Fact_Ratio.py` | Fact-related feature analysis |
| `NLP_FE.py` | NLP feature extraction |
| `NLP_ML.py` | Machine learning classification |
| `RAG_classify.py` | RAG-based classification |
| `extract_climate_articles.py` | Climate article extraction |
| `generate_prompts.py` | Prompt generation |
| `finetune.py` | Fine-tuning workflow |
| `RAG_NLP_Integration.py` | NLP and RAG integration |

## 📊 Results

The project explores the performance of traditional machine learning and RAG-based approaches.

| Model | Test Accuracy | Evaluation Accuracy |
|---|---:|---:|
| Logistic Regression | 0.916 | 0.793 |
| Random Forest | 0.930 | 0.714 |
| RAG_LLM | 0.990 | 0.690 |

These are previously recorded experimental results. Performance may vary depending on dataset distribution and evaluation conditions.

## 🔮 Future Improvements

- Real-time fake news detection.
- Improved model generalization.
- Integration with trusted news sources.
- Better RAG retrieval and ranking.
- Explainable AI for model predictions.
- Web-based interface for users.

## 👨‍💻 Author

**Awanish Singh**

GitHub: [awanishsingh123](https://github.com/awanishsingh123)

## ⭐ Support

If you find this project useful or interesting, consider giving the repository a star!

**Disclaimer:** This project is intended for educational and research purposes. Predictions should not be considered definitive verification of news authenticity.
