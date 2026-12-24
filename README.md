# Heart Disease Risk Mining: 319,795 CDC Health Surveys

A data mining project that asks whether answers to a short health survey can identify people who should be invited for a heart check-up. It uses the CDC's 2020 Behavioral Risk Factor Surveillance System (BRFSS) data and follows the CRISP-DM process, with classification, clustering and association rule mining.

**[Try the HeartCheck web demo](https://ajayduddu.github.io/heart-disease-data-mining/)** (runs the trained model in your browser)

![Classifier comparison](charts/fig18.png)

## Results at a glance

| Technique | Key result |
|---|---|
| Classification (7 algorithms) | Gradient Boosting: test ROC-AUC **0.841** on 63,959 unseen respondents, recall **80.5%** (91.2% at threshold 0.3) |
| Class imbalance | Class weights raised recall from 11.2% to 77.5% without discarding data |
| Feature selection | 10 of 23 features keep almost all signal (AUC 0.835 vs 0.837); selection beat PCA (0.820) |
| Clustering (K-Means, k = 4) | Two low-risk groups (3.3%, 5.3%) and two high-risk groups (~21%) with different causes |
| Association rules (Apriori) | Male + Age 65+ + Fair/poor health → Heart disease: 40.2% confidence, lift 4.7 |

## Dataset

[Personal Key Indicators of Heart Disease](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease) (K. Pytlak, Kaggle), a cleaned extract of the CDC BRFSS 2020 survey: 319,795 respondents, 17 features and the target `HeartDisease` (8.6% positive). A copy is in `data/heart_2020_cleaned.csv`.

## Repository contents

| Path | Contents |
|---|---|
| `Heart_Disease_Data_Mining_Project.ipynb` | Full analysis notebook with all outputs saved |
| `heart_disease_data_mining.py` | The same code as a plain script |
| `index.html` | HeartCheck web demo (logistic regression on 9 survey answers, test AUC 0.835) |
| `charts/` | The 18 figures |
| `data/` | The dataset |
| `docs/` | Project report (.docx) and presentation slides (.pptx) |

## Methods

- **Preparation:** quality checks, duplicate and outlier analysis, ordinal and one-hot encoding (23 features), stratified 80/20 split, class weights vs undersampling
- **Feature extraction and selection:** PCA, Mutual Information, Random Forest importance
- **Classification:** Logistic Regression, Naive Bayes, Decision Tree, K-Nearest Neighbours, Linear SVM, Random Forest, Gradient Boosting, with 5-fold cross-validation, grid search and threshold analysis
- **Clustering:** K-Means (elbow and silhouette) and hierarchical clustering (Ward linkage)
- **Association rules:** Apriori implemented with NumPy over 319,795 transactions

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Heart_Disease_Data_Mining_Project.ipynb
```

Keep the `data` folder next to the notebook. A full run takes about 5–25 minutes depending on the machine.

## Limitations

Self-reported 2020 telephone survey (US only); the target records whether a person has *ever* had heart disease; results show association, not causation. HeartCheck is a screening illustration, not a diagnostic tool or medical advice.

---
Ajaykumar Duddu · Introduction to Data Mining · New York Institute of Technology, Vancouver
