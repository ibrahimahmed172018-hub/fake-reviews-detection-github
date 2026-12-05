# Fake Reviews Detection

Detecting **computer-generated (fake) product reviews** with classical machine learning: TF-IDF text features plus linear classifiers.

## Problem

Online shoppers rely on reviews to make decisions, but many reviews are written by bots, not real customers. This project builds a binary classifier that labels a review as:

- **OR**: original, written by a human
- **CG**: computer-generated (fake)

## Dataset

**Fake Reviews Dataset** on Kaggle: https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset

- 40,432 reviews (40,420 after removing 12 duplicates)
- Columns: `category`, `rating`, `label` (`OR` / `CG`), `text_`
- Balanced classes across 10 Amazon product categories

> The CSV is not included in this repository. Download it from Kaggle and place `fake reviews dataset.csv` in the project root.

## Pipeline

1. **EDA**: checked missing values, removed duplicates, and looked at the label, category and rating distributions.
2. **Train / test split**: 80/20, stratified on the label (`OR → 0`, `CG → 1`).
3. **Feature engineering**: added character count, word count and exclamation count, then built a **TF-IDF** representation (unigrams + bigrams, 15,000 features).
4. **Baseline model**: Logistic Regression.
5. **Second model**: Linear SVM (`LinearSVC`). Random Forest (~89%) and Multinomial Naive Bayes (~86%) were also tried, and both scored lower.
6. **Evaluation**: Accuracy, Precision, Recall, F1-Score and a confusion matrix.

## Results

Test set: 8,084 reviews.

| Model               | Accuracy | Precision | Recall | F1-Score |
|---------------------|:--------:|:---------:|:------:|:--------:|
| Logistic Regression | 0.9341   | 0.9420    | 0.9250 | 0.9334   |
| **Linear SVM**      | **0.9435** | **0.9438** | **0.9431** | **0.9434** |

The **Linear SVM** is the best model, with **94.3% accuracy**.

## Visualizations

**Class balance and rating distribution**

![Label and rating distribution](images/eda_label_rating_distribution.png)

**Label vs. category**

![Label vs. category](images/cross_tab.png)

**Confusion matrix (Linear SVM)**

![Confusion matrix](images/confusion_matrix.png)

## How to Run

```bash
git clone https://github.com/<your-username>/fake-reviews-detection.git
cd fake-reviews-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Download "fake reviews dataset.csv" from Kaggle into this folder, then:
jupyter notebook fake_reviews_detection.ipynb
```

Run all cells. The figures are saved to `images/`.

## Project Structure

```
├── fake_reviews_detection.ipynb   # Main notebook
├── images/                        # Generated figures
├── requirements.txt
└── README.md
```

---

This project was built for the **Machine Learning** course at **Mansoura National University**.
