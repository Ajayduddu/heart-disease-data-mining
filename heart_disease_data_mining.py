# # Data Mining Project: Finding Heart Disease Risk in 319,795 Health Surveys
# **Course:** Introduction to Data Mining  **Student:** Ajaykumar Duddu (1361331)  **New York Institute of Technology, Vancouver**
# 
# ## 0. Project Overview
# **Problem:** Heart disease is the leading cause of death in the United States. Many of its risk factors (smoking, diabetes, inactivity,
# poor general health, older age) can be asked about in a short survey. If survey answers can identify the people most likely to have heart
# disease, a health service could invite them for a proper check-up (ECG, blood pressure, cholesterol test) before a heart attack happens.
# 
# **Dataset:** *Personal Key Indicators of Heart Disease*: a cleaned extract of the CDC's **2020 Behavioral Risk Factor Surveillance System (BRFSS)**
# telephone survey, published on Kaggle by Kamil Pytlak. **319,795 respondents × 17 features + 1 target** (`HeartDisease`: ever reported
# coronary heart disease or a heart attack).
# 
# **Methodology: CRISP-DM**
# 
# | Phase | What this notebook does |
# |---|---|
# | 1. Business understanding | Goal: flag people who should get a heart check-up |
# | 2. Data understanding | Statistics, class balance, risk by factor, distributions, correlations |
# | 3. Data preparation | Quality checks, duplicates, outliers, **encoding text categories**, imbalance (class weights vs undersampling), scaling, split |
# | 4. Feature extraction & selection | PCA, Mutual Information, Random-Forest importance |
# | 5. Modelling | **Classification** (7 algorithms), **Clustering** (K-Means, Hierarchical), **Association rules** (Apriori) |
# | 6. Evaluation | ROC-AUC, Recall, Precision, F1, 5-fold cross-validation, threshold analysis |
# 
# **Tools:** Python 3, pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn.

# ## 1. Setup

import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve,
                             classification_report, silhouette_score)
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
RS = 42
COL = {"No heart disease": "#3B6E9C", "Heart disease": "#B8323C"}   # same colours in every chart
ORDER = ["No heart disease", "Heart disease"]
print("Libraries loaded.")

# ## 2. Data Understanding
# ### 2.1 Load and inspect
# The CSV is in the `data/` folder next to this notebook.

raw = pd.read_csv("data/heart_2020_cleaned.csv")
print(f"Rows (survey respondents): {len(raw):,}   Columns: {raw.shape[1]}")
info = pd.DataFrame({"type": raw.dtypes.astype(str), "unique values": raw.nunique(),
                     "example": raw.iloc[0]})
info

raw.describe().T.round(2)

# Four columns are numeric (**BMI**, **PhysicalHealth** and **MentalHealth** = days of poor health in the last 30, **SleepTime** = hours per night).
# The other 14 are **text categories**: 9 yes/no questions, Sex, AgeCategory (13 bands), Race (6), Diabetic (4 answers) and GenHealth (5 levels).
# They must be encoded as numbers before most algorithms can use them (Section 3.3).

# ### 2.2 Class distribution

raw["Status"] = np.where(raw["HeartDisease"] == "Yes", "Heart disease", "No heart disease")
counts = raw["Status"].value_counts()[ORDER]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(ORDER, counts.values, color=[COL[c] for c in ORDER])
for i, v in enumerate(counts.values): ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
ax[0].set_title("Respondents per class"); ax[0].set_ylabel("count")
ax[1].pie(counts, labels=ORDER, autopct="%1.1f%%", startangle=90, colors=[COL[c] for c in ORDER])
ax[1].set_title("Class proportion")
plt.tight_layout(); plt.show()
print(counts.to_string())

# **Finding:** 292,422 people without heart disease and 27,373 with it (8.6%). This is a **strongly imbalanced** problem: fewer than 1 in 11 respondents is in the class we care about.

# ### 2.3 Heart disease rate by risk factor

y01 = (raw["HeartDisease"] == "Yes").astype(int)
base = y01.mean() * 100
yesno = ["Stroke", "KidneyDisease", "DiffWalking", "SkinCancer", "Smoking", "Asthma", "PhysicalActivity", "AlcoholDrinking"]
nice = {"Stroke": "Had a stroke", "KidneyDisease": "Kidney disease", "DiffWalking": "Difficulty walking", "SkinCancer": "Skin cancer",
        "Smoking": "Smoker (100+ cigarettes)", "Asthma": "Asthma", "PhysicalActivity": "Physically active", "AlcoholDrinking": "Heavy drinker"}
rates = pd.DataFrame({"Yes": [y01[raw[c] == "Yes"].mean() * 100 for c in yesno],
                      "No":  [y01[raw[c] == "No"].mean() * 100 for c in yesno]}, index=[nice[c] for c in yesno])
rates.loc["Male (vs female)"] = [y01[raw.Sex == "Male"].mean() * 100, y01[raw.Sex == "Female"].mean() * 100]
rates.loc["Diabetic (vs not)"] = [y01[raw.Diabetic == "Yes"].mean() * 100, y01[raw.Diabetic == "No"].mean() * 100]
rates = rates.sort_values("Yes")
fig, ax = plt.subplots(figsize=(11, 5.6))
yy = np.arange(len(rates))
ax.barh(yy + .2, rates["Yes"], .4, color="#B8323C", label="Yes")
ax.barh(yy - .2, rates["No"], .4, color="#A7B4C2", label="No")
ax.set_yticks(yy); ax.set_yticklabels(rates.index)
ax.axvline(base, ls="--", c="k", lw=1, label=f"overall rate {base:.1f}%")
ax.set_xlabel("% with heart disease"); ax.set_title("Heart disease rate by answer"); ax.legend(loc="center right")
plt.tight_layout(); plt.show()
rates.round(1).sort_values("Yes", ascending=False)

# **Finding:** a past stroke (36.4%), kidney disease (29.3%), difficulty walking (22.6%) and diabetes (22.0%) go with **2.5–4× the overall rate of 8.6%**. Smokers have double the rate of non-smokers (12.2% vs 6.0%), and men more than women (10.6% vs 6.7%). Physical activity halves it (7.1% vs 13.8%).

AGE_ORDER = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older"]
GEN_ORDER = ["Excellent", "Very good", "Good", "Fair", "Poor"]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))
r = y01.groupby(raw.AgeCategory).mean().reindex(AGE_ORDER) * 100
axes[0].bar(range(13), r.values, color="#B8323C"); axes[0].set_xticks(range(13)); axes[0].set_xticklabels([a.replace(" or older", "+") for a in AGE_ORDER], rotation=60)
axes[0].set_title("Heart disease rate by age group"); axes[0].set_ylabel("% with heart disease")
r = y01.groupby(raw.GenHealth).mean().reindex(GEN_ORDER) * 100
axes[1].bar(GEN_ORDER, r.values, color="#B8323C"); axes[1].set_title("…by self-rated general health")
for i, v in enumerate(r.values): axes[1].text(i, v + .4, f"{v:.1f}%", ha="center", fontsize=9)
sns.kdeplot(data=raw[raw.BMI <= 60], x="BMI", hue="Status", hue_order=ORDER, palette=COL, common_norm=False, fill=True, alpha=.35, ax=axes[2])
axes[2].set_title("BMI distribution by class")
plt.tight_layout(); plt.show()
print("By age:", (y01.groupby(raw.AgeCategory).mean().reindex(AGE_ORDER) * 100).round(1).to_dict())
print("By general health:", (y01.groupby(raw.GenHealth).mean().reindex(GEN_ORDER) * 100).round(1).to_dict())
print("Mean BMI:", raw.groupby("Status").BMI.mean().round(2).to_dict())

# **Finding:** age is the strongest pattern: the rate climbs from 0.6% at 18–24 to 22.6% at 80+. Self-rated health is almost as strong: 2.2% for 'excellent' vs 34.1% for 'poor'. BMI is only slightly higher among people with heart disease, so on its own it is a weak signal.

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for ax, col, ttl in zip(axes, ["PhysicalHealth", "MentalHealth", "SleepTime"],
                        ["Days of poor physical health (last 30)", "Days of poor mental health (last 30)", "Hours of sleep per night"]):
    m = raw.groupby("Status")[col].mean()
    sns.boxplot(data=raw, x="Status", y=col, order=ORDER, palette=COL, ax=ax, fliersize=1, showmeans=True,
                meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "k"})
    ax.set_title(f"{ttl}\nmean: {m[ORDER[0]]:.1f} vs {m[ORDER[1]]:.1f}", fontsize=11); ax.set_xlabel("")
plt.tight_layout(); plt.show()

# ## 3. Data Preparation

# ### 3.1 Data quality: missing values, duplicates, outliers

print("Missing values:", int(raw.isna().sum().sum()))
dups = raw.duplicated(subset=[c for c in raw.columns if c != "Status"])
print(f"Duplicate rows: {dups.sum():,} ({dups.mean()*100:.1f}%)")
print("Heart disease rate among duplicate rows:", round(y01[dups].mean() * 100, 1), "%")
top = raw[dups].drop(columns="Status").value_counts().head(1)
print("Most repeated answer pattern:", dict(zip(top.index.names, top.index[0])), "→", int(top.iloc[0]) + 1, "people")

# **Decision on duplicates: keep them.** With mostly yes/no answers and whole-number values, different people can easily give identical answers (for example
# young, healthy non-smokers who sleep 7 hours). There is no respondent ID to prove they are repeated records, and removing them would distort the population.

def iqr_flags(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return (s < q1 - 1.5 * i) | (s > q3 + 1.5 * i), q1 - 1.5 * i, q3 + 1.5 * i
rows = []
for c in ["BMI", "SleepTime", "PhysicalHealth", "MentalHealth"]:
    f, lo, hi = iqr_flags(raw[c])
    rows.append({"Feature": c, "Lower fence": round(lo, 1), "Upper fence": round(hi, 1), "Outliers": int(f.sum()),
                 "% of rows": round(f.mean() * 100, 1), "Heart disease rate among outliers %": round(y01[f].mean() * 100, 1)})
outl = pd.DataFrame(rows).set_index("Feature")
print("Sleep of 1–3 hours:", int((raw.SleepTime <= 3).sum()), "| sleep of 16+ hours:", int((raw.SleepTime >= 16).sum()))
outl

# **Decision on outliers: keep them, with reasons.** BMI and sleep outliers have a *higher* heart disease rate than average, so they carry real information.
# For PhysicalHealth and MentalHealth the IQR rule is misleading: most people answer 0 days, so any non-zero answer looks like an "outlier",
# even though 30 days is a valid and important answer. Tree models and standardisation are not badly affected by the few extreme values.

# ### 3.2 Encoding the text categories
# Every column has to become a number. I used the encoding that matches the meaning of each column:
# * **Yes/No questions and Sex** → 1/0
# * **AgeCategory** and **GenHealth** have a natural order → **ordinal codes** (age band 1–13; health 1 = excellent … 5 = poor)
# * **Diabetic** (4 answers) and **Race** (6 groups) have no order → **one-hot encoding** (one 0/1 column per answer, first dropped)

df = raw.copy()
for c in ["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "DiffWalking", "PhysicalActivity", "Asthma", "KidneyDisease", "SkinCancer"]:
    df[c] = (df[c] == "Yes").astype(int)
df["Sex"] = (df["Sex"] == "Male").astype(int)
df["AgeCategory"] = df["AgeCategory"].map({a: i + 1 for i, a in enumerate(AGE_ORDER)})
df["GenHealth"] = df["GenHealth"].map({g: i + 1 for i, g in enumerate(GEN_ORDER)})
df["Diabetic"] = df["Diabetic"].map({"No": "No", "No, borderline diabetes": "Borderline", "Yes": "Yes", "Yes (during pregnancy)": "Pregnancy"})
df = pd.get_dummies(df.drop(columns="Status"), columns=["Diabetic", "Race"], drop_first=True, dtype=int)
df.columns = [c.replace(" ", "_").replace("/", "_") for c in df.columns]
FEATURES = [c for c in df.columns if c != "HeartDisease"]
print(f"{len(FEATURES)} numeric features after encoding:"); print(FEATURES)
df.head()

# ### 3.3 Correlation with heart disease (after encoding)

tc = df.corr()["HeartDisease"].drop("HeartDisease").sort_values()
plt.figure(figsize=(9, 7.5))
tc.plot(kind="barh", color=["#B8323C" if v > 0 else "#3B6E9C" for v in tc])
plt.title("Correlation of each encoded feature with heart disease"); plt.xlabel("Pearson r"); plt.tight_layout(); plt.show()
print(tc.sort_values(ascending=False).round(3).head(8).to_string())

# **Finding:** the strongest single correlations are age (r = 0.23), general health (0.24), difficulty walking (0.20), stroke (0.20) and diabetes (0.18). All are weak to moderate, so a good model must **combine** many signals.

# ### 3.4 Train/test split and scaling

X_all, y_all = df[FEATURES], df["HeartDisease"]
X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.20, stratify=y_all, random_state=RS)
scaler = StandardScaler().fit(X_train)                 # fitted on training rows only: no leakage
Xtr = pd.DataFrame(scaler.transform(X_train), columns=FEATURES, index=X_train.index)
Xte = pd.DataFrame(scaler.transform(X_test), columns=FEATURES, index=X_test.index)
print(f"Training set: {len(X_train):,} rows, heart disease rate {y_train.mean():.4f}")
print(f"Test set:     {len(X_test):,} rows, heart disease rate {y_test.mean():.4f}")

# ### 3.5 Handling the class imbalance: two methods compared
# A model that always says *no heart disease* is already 91% accurate, and useless. I compared two standard fixes:
# **class weights** (a mistake on the rare class costs more) and **random undersampling** (train on a 50/50 sample).

def evaluate(name, model, Xa, ya):
    model.fit(Xa, ya); p = model.predict(Xte)
    s = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(Xte)
    return {"Approach": name, "Training rows": len(ya), "Accuracy": accuracy_score(y_test, p), "Recall": recall_score(y_test, p, zero_division=0),
            "Precision": precision_score(y_test, p, zero_division=0), "F1": f1_score(y_test, p, zero_division=0), "ROC-AUC": roc_auc_score(y_test, s)}
rng = np.random.RandomState(RS)
pos = y_train[y_train == 1].index; neg = y_train[y_train == 0].index
under = pos.union(pd.Index(rng.choice(neg, size=len(pos), replace=False)))
imb = pd.DataFrame([
    evaluate("Always 'no heart disease'", DummyClassifier(strategy="most_frequent"), Xtr, y_train),
    evaluate("Logistic Regression, no fix", LogisticRegression(max_iter=2000), Xtr, y_train),
    evaluate("Logistic Regression + class weights", LogisticRegression(max_iter=2000, class_weight="balanced"), Xtr, y_train),
    evaluate("Logistic Regression + undersampling", LogisticRegression(max_iter=2000), Xtr.loc[under], y_train.loc[under]),
]).set_index("Approach")
imb.round(4)

# **Decision:** without a fix, Logistic Regression is 91.6% accurate but finds only 11.2% of people with heart disease. Both fixes raise recall to about 78%
# (77.5% and 77.7%) with the same ROC-AUC (0.837). **Undersampling** trains on only 43,796 rows and throws away 212,040 healthy training rows, while **class weights** keep all the data, so I use class weights for every model below.

# ## 4. Feature Extraction & Selection
# ### 4.1 PCA

pca_full = PCA().fit(Xtr)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n90 = int(np.argmax(cum >= .90) + 1); nF = len(FEATURES)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
ax[0].bar(range(1, nF + 1), pca_full.explained_variance_ratio_, color="#7FA7C9", label="individual")
ax[0].plot(range(1, nF + 1), cum, "o-", color="#B8323C", label="cumulative")
ax[0].axhline(.9, ls="--", c="grey"); ax[0].axvline(n90, ls="--", c="grey")
ax[0].set_title(f"Scree plot: {n90} of {nF} components for 90% of the variance"); ax[0].set_xlabel("component"); ax[0].legend()
pca2 = PCA(2).fit(Xtr)
samp = Xte.sample(6000, random_state=RS)
Z = pca2.transform(samp); st = y_test.loc[samp.index]
for lab, v in [("No heart disease", 0), ("Heart disease", 1)]:
    m = (st == v).values
    ax[1].scatter(Z[m, 0], Z[m, 1], s=6, alpha=.45 if v == 0 else .7, c=COL[lab], label=lab)
ax[1].set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)"); ax[1].set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)")
ax[1].set_title("6,000 test respondents on PC1 and PC2"); ax[1].legend(markerscale=3)
plt.tight_layout(); plt.show()
print(f"PC1 = {pca_full.explained_variance_ratio_[0]*100:.1f}%, PC1+PC2 = {cum[1]*100:.1f}%, {n90} of {nF} components reach 90%")
print("PC1 top loadings:"); print(pd.Series(pca_full.components_[0], index=FEATURES).sort_values(key=abs, ascending=False).head(6).round(2).to_string())

# **Finding:** the information is spread thinly: PC1 explains only 13.3% of the variance and 18 of 23 components are needed for 90%. PC1 is a 'chronic poor health' axis (general health, diabetes, difficulty walking, physical health days, inactivity). People with heart disease sit towards that end but overlap heavily with everyone else.

# ### 4.2 Feature selection

sub = X_train.sample(60000, random_state=RS)
disc = [X_all[c].nunique() <= 13 for c in FEATURES]
mi = pd.Series(mutual_info_classif(sub, y_train.loc[sub.index], discrete_features=disc, random_state=RS), index=FEATURES)
rf_sel = RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=RS).fit(Xtr, y_train)
imp = pd.Series(rf_sel.feature_importances_, index=FEATURES)
fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
mi.sort_values().plot(kind="barh", ax=ax[0], color="#7FA7C9"); ax[0].set_title("Mutual Information with heart disease")
imp.sort_values().plot(kind="barh", ax=ax[1], color="#D98C8C"); ax[1].set_title("Random-Forest feature importance")
plt.tight_layout(); plt.show()
ranking = (mi.rank(ascending=False) + imp.rank(ascending=False)).sort_values()
TOP = list(ranking.index[:10])
print("Top 10 features (combined ranking):", TOP)

def quick(Xa, Xb):
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xa, y_train)
    pr = m.predict_proba(Xb)[:, 1]; p = (pr >= .5).astype(int)
    return [Xa.shape[1], roc_auc_score(y_test, pr), recall_score(y_test, p), f1_score(y_test, p)]
pcaN = PCA(n90).fit(Xtr)
comp = pd.DataFrame([quick(Xtr, Xte), quick(Xtr[TOP], Xte[TOP]), quick(Xtr[TOP[:5]], Xte[TOP[:5]]),
                     quick(pcaN.transform(Xtr), pcaN.transform(Xte))],
                    columns=["Inputs", "ROC-AUC", "Recall", "F1"],
                    index=[f"All {nF} features", "Top 10 selected", "Top 5 selected", f"{n90} PCA components"])
comp.round(4)

# **Finding:** the top 10 features keep almost all the predictive power (ROC-AUC 0.835 vs 0.837 with all 23). PCA does worse (0.820, recall 71.2%) because it compresses variance, not heart-disease signal. **Selection beats extraction** here, and the key questions are age, general health, difficulty walking, diabetes, stroke, physical health days, sex, kidney disease and smoking.

# ## 5. Modelling A: Classification
# Seven algorithms, with class weights where supported, scored by **5-fold stratified cross-validation (ROC-AUC)** on the 255,836 training rows and then
# tested once on the **63,959 unseen test rows**. K-NN compares every test row with every stored training row, so it is trained on a 50,000-row stratified sample.

knn_idx = X_train.groupby(y_train, group_keys=False).apply(lambda g: g.sample(frac=50000/len(X_train), random_state=RS)).index
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Naive Bayes":         GaussianNB(),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=RS),
    "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=51, n_jobs=-1),
    "Linear SVM":          LinearSVC(C=0.1, class_weight="balanced"),
    "Random Forest":       RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=RS),
    "Gradient Boosting":   HistGradientBoostingClassifier(class_weight="balanced", random_state=RS),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
rows, scores, preds, cv_scores = [], {}, {}, {}
for name, m in models.items():
    t = time.time()
    Xa, ya = (Xtr.loc[knn_idx], y_train.loc[knn_idx]) if name == "K-Nearest Neighbours" else (Xtr, y_train)
    cvs = cross_val_score(m, Xa, ya, cv=cv, scoring="roc_auc", n_jobs=1)
    m.fit(Xa, ya)
    s = m.decision_function(Xte) if name == "Linear SVM" else m.predict_proba(Xte)[:, 1]
    if name == "K-Nearest Neighbours":                      # no class weights in KNN: use the base-rate threshold
        p = (s >= y_train.mean()).astype(int)
    elif name == "Naive Bayes":
        p = (s >= .5).astype(int)
    else:
        p = m.predict(Xte)
    scores[name], preds[name], cv_scores[name] = s, p, cvs
    rows.append({"Model": name, "CV ROC-AUC": cvs.mean(), "CV std": cvs.std(), "Test ROC-AUC": roc_auc_score(y_test, s),
                 "Recall": recall_score(y_test, p), "Precision": precision_score(y_test, p), "F1": f1_score(y_test, p),
                 "Accuracy": accuracy_score(y_test, p), "Time (s)": time.time() - t})
    print(f"{name:22s} done in {time.time()-t:5.1f}s", flush=True)
results = pd.DataFrame(rows).set_index("Model").sort_values("Test ROC-AUC", ascending=False)
results.round(4)

# **Finding:** Gradient Boosting is best (test ROC-AUC 0.841, recall 80.5%), but Random Forest, Logistic Regression and Linear SVM are within 0.004. Cross-validation is very stable (std ≤ 0.004) thanks to the data size. Naive Bayes has the highest accuracy (81.8%) but the lowest recall (54.3%): accuracy is the wrong yardstick here.

fig, ax = plt.subplots(figsize=(13, 5))
results[["Accuracy", "Precision", "Recall", "F1", "Test ROC-AUC"]].plot(kind="bar", ax=ax, width=.82, colormap="Set2")
ax.set_ylim(0, 1.12); ax.set_title("Classifier comparison on 63,959 unseen test respondents"); ax.legend(ncol=5, loc="upper center", fontsize=9, frameon=False)
plt.xticks(rotation=15); plt.tight_layout(); plt.show()
plt.figure(figsize=(12, 4.2))
sns.boxplot(data=pd.DataFrame(cv_scores)); plt.xticks(rotation=15)
plt.title("5-fold cross-validation ROC-AUC (stability)"); plt.ylabel("ROC-AUC"); plt.tight_layout(); plt.show()

# ### 5.1 Confusion matrices and ROC curves

fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
for ax, (name, p) in zip(axes.ravel(), preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, p), display_labels=["No HD", "Heart dis."]).plot(ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.set_title(name, fontsize=11)
axes.ravel()[-1].axis("off")
plt.suptitle("Confusion matrices on the 63,959-row test set", fontsize=14); plt.tight_layout(); plt.show()

plt.figure(figsize=(7.5, 6.5))
for name in results.index:
    fpr, tpr, _ = roc_curve(y_test, scores[name])
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC {roc_auc_score(y_test, scores[name]):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="random guess")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate (recall)"); plt.title("ROC curves"); plt.legend(fontsize=8.5, loc="lower right")
plt.tight_layout(); plt.show()

# ### 5.2 Tuning the best model family (Gradient Boosting)

grid = GridSearchCV(HistGradientBoostingClassifier(class_weight="balanced", random_state=RS),
                    {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31, 63], "max_iter": [200]},
                    cv=StratifiedKFold(3, shuffle=True, random_state=RS), scoring="roc_auc", n_jobs=1).fit(Xtr, y_train)
best = grid.best_estimator_
best_scores = best.predict_proba(Xte)[:, 1]
print("Best parameters:", grid.best_params_, "| CV ROC-AUC =", round(grid.best_score_, 4))
print("Test ROC-AUC of tuned model:", round(roc_auc_score(y_test, best_scores), 4))
print(classification_report(y_test, (best_scores >= .5).astype(int), target_names=["No heart disease", "Heart disease"], digits=3))

# ### 5.3 Choosing the decision threshold
# How many people a clinic invites for a check-up is a budget decision. The threshold sets the trade-off between finding cases (recall) and avoiding false alarms (precision).

prec, rec, thr = precision_recall_curve(y_test, best_scores)
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(thr, prec[:-1], lw=2, color="#7FA7C9", label="Precision")
ax.plot(thr, rec[:-1], lw=2, color="#B8323C", label="Recall")
ax.plot(thr, f1s, lw=2, color="#444", ls="--", label="F1")
tb = thr[np.argmax(f1s)]
ax.axvline(.5, c="grey", lw=1); ax.axvline(tb, c="k", lw=1, ls=":")
ax.set_xlabel("decision threshold on predicted score"); ax.set_title("Precision, recall and F1 vs threshold (tuned Gradient Boosting)"); ax.legend()
plt.tight_layout(); plt.show()
tab = []
for t in [0.3, 0.4, 0.5, round(float(tb), 2), 0.8]:
    p = (best_scores >= t).astype(int)
    tab.append({"Threshold": t, "Flagged people": int(p.sum()), "Recall": recall_score(y_test, p), "Precision": precision_score(y_test, p),
                "F1": f1_score(y_test, p), "Accuracy": accuracy_score(y_test, p)})
thr_table = pd.DataFrame(tab).set_index("Threshold")
thr_table.round(3)

# **Finding:** tuning did not beat the default settings (test AUC 0.841 either way), so the limit is the information in the survey. The threshold matters far more: at 0.5 the model finds 80.8% of cases by flagging 20,553 of 63,959 people; at 0.3 it finds 91.2% but flags 30,251.

# ### 5.4 Interpretable model: decision-tree rules

small_tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RS).fit(X_train, y_train)    # original units
plt.figure(figsize=(22, 8))
plot_tree(small_tree, feature_names=FEATURES, class_names=["No heart disease", "Heart disease"], filled=True, rounded=True, fontsize=10, impurity=False, proportion=True)
plt.title("Depth-3 decision tree on original units (readable check-up rules)"); plt.show()
print("Depth-3 tree test ROC-AUC:", round(roc_auc_score(y_test, small_tree.predict_proba(X_test)[:, 1]), 4),
      "| recall:", round(recall_score(y_test, small_tree.predict(X_test)), 3))

# ## 6. Modelling B: Clustering (unsupervised)
# Without the heart disease label, does the population fall into health profiles with different levels of risk?

ks = range(2, 9); inertia, sil = [], []
sil_idx = Xtr.sample(15000, random_state=RS).index
for k in ks:
    km = KMeans(n_clusters=k, n_init=5, random_state=RS).fit(Xtr)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xtr.loc[sil_idx], km.predict(Xtr.loc[sil_idx])))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(ks, inertia, "o-"); ax[0].set_title("Elbow method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("inertia (SSE)")
ax[1].plot(ks, sil, "o-", color="#B8323C"); ax[1].set_title("Silhouette score (15,000-row sample)"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.show()
print("Silhouette by k:", dict(zip(ks, np.round(sil, 3))))

K = 4
km = KMeans(n_clusters=K, n_init=10, random_state=RS).fit(scaler.transform(X_all))
df["Cluster"] = km.labels_
prof = df.groupby("Cluster").agg(People=("HeartDisease", "size"), HeartDiseaseRate=("HeartDisease", "mean"), Age=("AgeCategory", "mean"),
                                 GenHealth=("GenHealth", "mean"), DiffWalking=("DiffWalking", "mean"), Diabetic=("Diabetic_Yes", "mean"),
                                 Stroke=("Stroke", "mean"), Smoking=("Smoking", "mean"), PhysicalActivity=("PhysicalActivity", "mean"),
                                 BMI=("BMI", "mean"), PhysicalHealth=("PhysicalHealth", "mean"), MentalHealth=("MentalHealth", "mean"))
prof = prof.sort_values("HeartDiseaseRate")
prof["HeartDiseaseRate"] *= 100
prof.round(2)

# names chosen after reading the profile table above (clusters sorted by heart disease rate)
cnames = dict(zip(prof.index, ["A · Younger adults", "B · Middle-aged, active", "C · Poor physical & mental health", "D · Older, diabetic"]))
prof.index = [cnames[c] for c in prof.index]
pal = dict(zip(prof.index, ["#3B6E9C", "#8FB0CC", "#E0A07E", "#B8323C"]))
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].bar([n.replace(" · ", "\n").replace(" & ", " &\n").replace(", ", ",\n") for n in prof.index], prof.HeartDiseaseRate, color=list(pal.values()))
for i, v in enumerate(prof.HeartDiseaseRate): ax[0].text(i, v + .3, f"{v:.1f}%", ha="center")
ax[0].axhline(base, ls="--", c="k", lw=1); ax[0].set_ylabel("% with heart disease"); ax[0].set_title("Heart disease rate in each K-Means cluster (label never used)")
ax[0].tick_params(axis="x", labelsize=9)
cl = df.loc[samp.index, "Cluster"].map(cnames)
for lab in prof.index:
    m = (cl == lab).values
    ax[1].scatter(Z[m, 0], Z[m, 1], s=6, alpha=.5, c=pal[lab], label=lab)
ax[1].set_title("Clusters in PCA space (same 6,000 test rows)"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].legend(markerscale=3, fontsize=8)
plt.tight_layout(); plt.show()
prof[["People", "HeartDiseaseRate"]].round(1)

# **Choice of k:** silhouette scores are low for every k (0.09–0.24), normal for overlapping survey answers. I used **k = 4** because it splits the population into four profiles that are easy to describe and act on.
# 
# **Finding:** without the label, K-Means finds two low-risk groups (A 3.3%, B 5.3%; 245,409 people) and two high-risk groups with about 21% heart disease, **6× the risk of group A**, for different reasons. Group C (34,503) reports 17 days of poor physical health a month and 73% have difficulty walking. Group D (39,883) is older and 98% diabetic. That is useful for public health: the two high-risk groups need different messages.

hsamp = Xtr.sample(3000, random_state=RS)
L = linkage(hsamp, method="ward")
plt.figure(figsize=(14, 5))
dendrogram(L, truncate_mode="lastp", p=30, leaf_rotation=90, color_threshold=L[-3, 2])
plt.title("Hierarchical clustering dendrogram (Ward linkage, 3,000-row sample, last 30 merges)"); plt.ylabel("distance")
plt.tight_layout(); plt.show()
hc = fcluster(L, t=4, criterion="maxclust")
hrate = pd.Series(y_train.loc[hsamp.index].values).groupby(hc).agg(["size", "mean"])
hrate["mean"] = (hrate["mean"] * 100).round(1); hrate.columns = ["People", "Heart disease %"]
print("Hierarchical clusters on the sample:"); print(hrate.sort_values("Heart disease %").to_string())

# ## 7. Modelling C: Association Rule Mining (Apriori)
# Each respondent becomes a "basket" of items (e.g. `Smoker`, `Diabetic`, `Age 65+`, `Health fair/poor`, `Short sleep (≤5 h)`).
# Apriori, implemented with NumPy boolean columns, counts support over all **319,795 transactions**.

items = pd.DataFrame({
    "Male": raw.Sex == "Male", "Age 65+": df.AgeCategory >= 10, "Age <40": df.AgeCategory <= 4,
    "Smoker": raw.Smoking == "Yes", "Diabetic": raw.Diabetic == "Yes", "Stroke": raw.Stroke == "Yes",
    "Kidney disease": raw.KidneyDisease == "Yes", "DiffWalking": raw.DiffWalking == "Yes", "Inactive": raw.PhysicalActivity == "No",
    "Active": raw.PhysicalActivity == "Yes", "Health fair/poor": raw.GenHealth.isin(["Fair", "Poor"]),
    "Health exc./very good": raw.GenHealth.isin(["Excellent", "Very good"]), "Obese (BMI≥30)": raw.BMI >= 30,
    "Healthy weight (BMI<25)": raw.BMI < 25, "Short sleep (≤5 h)": raw.SleepTime <= 5, "Non-smoker": raw.Smoking == "No",
    "HEART DISEASE": raw.HeartDisease == "Yes", "NO HEART DISEASE": raw.HeartDisease == "No"})
M = items.values; names_i = list(items.columns); N = len(M)
print(f"{N:,} transactions × {len(names_i)} items")

def apriori(min_sup=0.01, max_len=4):
    freq = {}
    level = [(i,) for i in range(M.shape[1]) if M[:, i].mean() >= min_sup]
    for s in level: freq[s] = M[:, s[0]].mean()
    k = 2
    while level and k <= max_len:
        prev = set(level)
        cands = sorted({tuple(sorted(set(a) | set(b))) for a in level for b in level if len(set(a) | set(b)) == k})
        cands = [c for c in cands if all(s in prev for s in combinations(c, k - 1))]      # Apriori pruning
        level = []
        for c in cands:
            s = M[:, list(c)].all(axis=1).mean()
            if s >= min_sup: freq[c] = s; level.append(c)
        k += 1
    return freq

t = time.time(); freq = apriori(0.01, 4)
print(f"Frequent itemsets: {len(freq):,} (found in {time.time()-t:.1f}s)")
rules = []
for tgt in ["HEART DISEASE", "NO HEART DISEASE"]:
    ti = names_i.index(tgt); b = M[:, ti].mean()
    for iset, s in freq.items():
        if ti in iset and len(iset) > 1:
            ante = tuple(i for i in iset if i != ti)
            if any(names_i[i] in ("HEART DISEASE", "NO HEART DISEASE") for i in ante): continue
            conf = s / freq[ante]
            rules.append({"IF": " + ".join(names_i[i] for i in ante), "THEN": tgt, "support": s, "confidence": conf, "lift": conf / b,
                          "people matching IF": int(round(freq[ante] * N))})
rules = pd.DataFrame(rules)
hd_rules = rules[rules.THEN == "HEART DISEASE"].sort_values("lift", ascending=False)
no_rules = rules[rules.THEN == "NO HEART DISEASE"].sort_values("confidence", ascending=False)
print("Rules → HEART DISEASE:", len(hd_rules), "| Rules → NO HEART DISEASE:", len(no_rules))
hd_rules.head(10).round(3)

no_rules.head(5).round(4)

fig, ax = plt.subplots(figsize=(10.5, 6))
s_ = ax.scatter(hd_rules.support * 100, hd_rules.confidence * 100, c=hd_rules.lift, s=hd_rules.lift * 22, cmap="YlOrRd", edgecolor="k", alpha=.85)
plt.colorbar(s_, label="lift")
ax.axhline(base, ls="--", c="grey"); ax.text(ax.get_xlim()[1], base + .8, f"base rate {base:.1f}% ", ha="right", color="grey")
ax.set_xlabel("support (% of all respondents)"); ax.set_ylabel("confidence (% with heart disease)")
ax.set_title(f"{len(hd_rules)} association rules predicting HEART DISEASE")
plt.tight_layout(); plt.show()

# **Finding:** Apriori found 1,062 frequent itemsets and 107 rules for heart disease. The strongest is **Male + Age 65+ + Fair/poor health → Heart disease**: 40.2% of the 9,323 people with all three have heart disease, **4.7× the base rate**. A past stroke on its own gives 36.4% (lift 4.2). On the other side, *under 40 + excellent/very good health + non-smoker* means no heart disease 99.5% of the time.

# ## 8. Evaluation Summary

summary = results[["Test ROC-AUC", "Recall", "Precision", "F1"]].copy()
pb = (best_scores >= .5).astype(int)
summary.loc["Gradient Boosting (tuned)"] = [roc_auc_score(y_test, best_scores), recall_score(y_test, pb), precision_score(y_test, pb), f1_score(y_test, pb)]
summary = summary.sort_values("Test ROC-AUC")
plt.figure(figsize=(10, 5.2))
plt.barh(summary.index, summary["Test ROC-AUC"], color=["#B8323C" if "tuned" in i else "#7FA7C9" for i in summary.index])
for i, v in enumerate(summary["Test ROC-AUC"]): plt.text(v + .002, i, f"{v:.3f}", va="center")
plt.xlim(.7, .87); plt.xlabel("ROC-AUC on 63,959 test respondents"); plt.title("Final comparison: ROC-AUC of every classifier")
plt.tight_layout(); plt.show()
summary.sort_values("Test ROC-AUC", ascending=False).round(4)

# ## 9. Conclusions
# 1. **Data:** 319,795 real survey responses, no missing values, 18,078 duplicates and the outliers kept on purpose, and 14 text columns encoded (ordinal for age and health, one-hot for diabetes status and race) into 23 features. Heart disease affects 8.6%.
# 2. **Imbalance:** an "always healthy" model is 91.4% accurate and finds no one. Class weights and undersampling both raise Logistic Regression's recall from 11.2% to about 78%; class weights keep all the data.
# 3. **Feature extraction and selection:** 18 PCA components are needed for 90% of the variance, but 10 selected features keep almost all the predictive power (AUC 0.835 vs 0.837).
# 4. **Classification:** Gradient Boosting is best (test ROC-AUC 0.841, recall 80.5%). At threshold 0.3 it finds 91.2% of cases. The top four models are within 0.004 AUC: the survey's information, not the algorithm, sets the limit.
# 5. **Clustering:** K-Means, without labels, found two low-risk and two high-risk profiles (3.3% to 21.1% heart disease). The high-risk groups have different causes: chronic poor physical health vs older diabetics.
# 6. **Association rules:** Male + Age 65+ + Fair/poor health → Heart disease (40.2% confidence, lift 4.7).
# 
# **Limitations:** self-reported 2020 telephone survey; heart disease means *ever reported* coronary disease or heart attack, so some answers describe the past; association, not cause. The model is a **check-up screening aid**, not a diagnosis.
# 
# ### References
# - Centers for Disease Control and Prevention (2020). *Behavioral Risk Factor Surveillance System Survey Data*.
# - Pytlak, K. (2022). *Personal Key Indicators of Heart Disease* [Dataset]. Kaggle. https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease
# - Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
# - Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*.
# - Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. *Proc. VLDB*.

