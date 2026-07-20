# FUTURE_ML_02 — Support Ticket Classification

**Future Interns · Machine Learning Track · Task 2**

An end-to-end machine learning system that automatically **classifies customer support
tickets into categories** and **assigns a priority level (High / Medium / Low)**, helping
support teams route and respond to tickets faster.

## Problem

Support teams receive large volumes of tickets that must be sorted by type and urgency
before they can be handled. This project automates that triage with two ML models plus a
lightweight business-rule layer for urgency.

## Dataset

[Customer IT Support – Multilingual Tickets](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets).
Real ticket text where the category and priority genuinely correlate with the content
(unlike some synthetic ticket datasets where labels are effectively random). Key columns:

| Column | Role |
|---|---|
| `Subject` + `Body` | input text |
| `Queue` | category label (department) |
| `Priority` | priority label (Critical/High → High) |
| `Language` | filtered to English |

Download the CSV and place it in the `data/` folder. The notebook **auto-detects** any CSV
there and normalizes column names, so the exact filename doesn't matter.

## Approach

1. **EDA** — inspect category & priority distributions, missing values.
2. **Text preprocessing** — lowercase, strip URLs/placeholders/non-letters, remove
   stopwords, lemmatize (NLTK).
3. **Features** — TF-IDF with unigrams + bigrams.
4. **Model A — Category:** TF-IDF + Linear SVM.
5. **Model B — Priority:** TF-IDF + Logistic Regression, mapped to 3 tiers, combined
   with an urgency keyword rule.
6. **Evaluation** — accuracy, precision/recall/F1, confusion matrices.
7. **Inference** — `classify_ticket(subject, description)` returns category + final priority.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook support_ticket_classification.ipynb
```

Run the cells top to bottom. Trained models are saved to `models/`, plots to `outputs/`.

## Project structure

```
FUTURE_ML_02/
├── support_ticket_classification.ipynb   # main notebook
├── data/                                  # place customer_support_tickets.csv here
├── models/                                # saved .joblib models
├── outputs/                               # generated plots
├── requirements.txt
└── README.md
```

## Tech stack

Python · pandas · scikit-learn · NLTK · Matplotlib / Seaborn · Jupyter

## Skills demonstrated

Text preprocessing · NLP classification · priority logic · model evaluation · support analytics

## Results

Metrics and confusion matrices are produced when you run the notebook on the full dataset
(see `outputs/`). Category classification performs strongly; priority is intentionally
combined with business rules since text alone is a weak urgency signal — a realistic design
choice discussed in the notebook's conclusion.
