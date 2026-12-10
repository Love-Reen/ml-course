# Machine Learning Coursework

Notebooks from my machine learning course, covering supervised classification, unsupervised learning, NLP and time series. Each notebook is self-contained, explains its steps in plain language and opens in Colab.

| Notebook | Techniques | Status |
|---|---|---|
| [**Loan approval model**](notebooks/loan_approval_model.ipynb) | Cost-sensitive classification framing, EDA, outlier and leakage checks, Mann-Whitney and chi-square tests | In progress: framing and EDA done, modelling next |
| [**DataVine: unsupervised learning**](notebooks/datavine_unsupervised_learning.ipynb) | Scaling, PCA, k-NN with GridSearchCV, cosine-similarity recommender, K-Means vs Gaussian mixture clustering | Complete |
| [**Amazon reviews: NLP and time series**](notebooks/amazon_reviews_nlp_timeseries.ipynb) | Text cleaning, word and bigram frequencies, monthly resampling, rolling averages | Parts 1–2 complete; Part 3 (neural network) not started |

## Highlights

### Loan approval model: FinTech Innovations
- **Framed around business cost, not accuracy.** A wrongful approval (≈$50K default) costs 6.25× a wrongful denial (≈$8K lost profit). The approval threshold therefore works out at P(approve) > 0.86, not the default 0.5.
- 20,000 applications with a 24% approval rate. Checked missing values, IQR outliers and differences between approved and denied applicants (all p < 0.001).
- **Found target leakage.** `RiskScore` separates approved from denied loans almost perfectly (ROC AUC 0.013, which is 0.987 inverted), so it is excluded as a feature. `MonthlyLoanPayment` may also be set after the decision.
- Found data inconsistencies: 195 rows where annual income ≠ 12 × monthly income, and 4,801 rows where net worth ≠ assets − liabilities.

### DataVine: three unsupervised tasks
- **Wine classification:** PCA kept 10 components (96.2% of variance). GridSearchCV over 75 k-NN settings chose k = 18 with Euclidean distance (97.9% cross-validation accuracy), and the model scored 100% on the 36-bottle test set. Scaling and PCA were fitted on training data only.
- **Chicken-feed recommender:** cosine similarity on standardised weight profiles groups casein and sunflower (high growth) apart from linseed, soybean and horsebean (low growth).
- **US arrests clustering:** the elbow method and BIC both pick 2 clusters. K-Means and a Gaussian mixture agree on 49 of 50 states, separating high-crime and low-crime states.

### Amazon reviews
- 98% of the 997 reviews date from 2010–2014. Volume peaked in December 2012, and monthly ratings sit between about 3.5 and 4.5.
- Common words point to battery life, the touch screen and the SD card slot as customers' main concerns.

## Data

- `data/financial_loan_data.csv`: 20,000 loan applications with 35 columns (included)
- Wine is loaded from scikit-learn, and Chickwts and USArrests from the [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) collection.
- `amazon_reviews_lab.csv` is course-provided and not included.

## Setup

```bash
conda env create -f environment.yml
conda activate ml-env
jupyter notebook
```

## Author

**Doreen Wathimu Gitari**, Data Analyst · [GitHub](https://github.com/Love-Reen)
