# Fake-news-detection

The spread of misinformation leads to societal polarization and the development of conspiracy theories. It is a way to sabotage social welfare and a source of destabilization in the modern world. This projects was initiated to see possibilities to tackle this problem and see how well AI-based detectors perform at the detection of disinformation.

A **NLP_Features** directory contains my implementation of the solution with the Traditional NLP features extracted from articles.
The **RAG_LLM** folder contains an implementation of RAG LLM for this problem.

## Structure
```

├── NLP_Features                      
  ├── know_base.csv                  # CSV file with factual statements (knowledge base)
  ├── Exrtact_WelFake.py             # Extract climate change articles
  ├── NLP_FE.py                      # NLP feature extraction script
  ├── Fact_Ratio.py                  # Knowledge base matching script
  ├── NLP_ML.py                      # Final classification model training script
  └── README.md                      # Readme for NLP
├── RAG_LLM                          
  ├── extract_climate_articles.py    # Extracts climate-related articles from the WELFake dataset using keyword filtering
  ├── generate_prompts.py            # Retrieves context from a knowledge base and generates prompts for fine-tuning
  ├── finetune_flan_t5.py            # Fine-tunes [FLAN-T5](https://huggingface.co/google/flan-t5-base) using the prepared prompts
  ├── classify_articles.py           # Classifies new articles using the fine-tuned model
  ├── know_base.csv                  # A CSV file containing factual climate knowledge for semantic retrieval
  └── README.md                      # Readme for RAG LLM
└── README.md                        # ← You are here
```

## Results

The Random Forest has obtained high performance on test data while low on out-of-domain data. 
On the other hand, there is the Logistic regression model, which has obtained better generalization.
RAG_LLM obtained very good results when tested on the same dataset, but much worse on the evaluation dataset, suggesting that the distribution of data is very different in feature space.
The fact that the same situation occurred both for the NLP machine learning approaches and RAG LLM proves that point.

| **Model**      | **Test** | **Evaluation** |
|---------------------|---------------|---------------------|
| Logistic regression | 0.916         | 0.793               |
| Random Forest       | 0.930         | 0.714               |
| RAG_LLM             | 0.99          | 0.69                |

