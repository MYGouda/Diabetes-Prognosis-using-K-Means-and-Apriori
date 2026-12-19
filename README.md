# Diabetes Prognosis: K-Means Clustering and Apriori Association Rule Mining

An exploratory data-mining project combining **K-Means clustering** and **Apriori association rule mining** to investigate patterns in the Pima Indians Diabetes dataset.

> **Important:** This is an educational and exploratory analysis project. It is not a clinically validated diagnostic, prediction, or risk-assessment system.

## Table of contents

- [Project overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
  - [Exploratory data analysis and preprocessing](#1-exploratory-data-analysis-and-preprocessing)
  - [K-Means clustering](#2-k-means-clustering)
  - [Class-specific Apriori analysis](#3-class-specific-apriori-analysis)
  - [Cluster-specific Apriori analysis](#4-cluster-specific-apriori-analysis)
- [Key findings](#key-findings)
- [Visualisations](#visualisations)
- [Technologies](#technologies)
- [Project structure](#project-structure)
- [Reproducing the analysis](#reproducing-the-analysis)
- [Limitations and responsible interpretation](#limitations-and-responsible-interpretation)

## Project overview

The project investigates the dataset through two complementary analyses:

1. **Class-specific association mining:** Apriori is applied separately to diabetic and non-diabetic records to compare the patterns found in each group.
2. **Cluster-specific association mining:** K-Means is used to segment records based on eight input features. Apriori is then applied independently within each cluster.

The purpose is to explore how feature combinations and associations differ across the groups. The analysis is descriptive: it does not establish causation or demonstrate that the discovered rules can predict diabetes for unseen patients.

## Objectives

- Inspect the dataset, feature distributions, outcome balance, and invalid or missing values.
- Prepare the data separately for clustering and association-rule mining.
- Use K-Means to create exploratory patient segments from eight numeric input features.
- Compare cluster sizes and their observed diabetes-outcome distributions.
- Mine association rules separately for diabetic and non-diabetic records.
- Mine association rules independently within each K-Means cluster.
- Compare rule support, confidence, and lift across the analyses.

## Dataset

The project uses the **Pima Indians Diabetes dataset**, containing **768 records** and **9 columns**.

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skin-fold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | Diabetes outcome: `0` = non-diabetic, `1` = diabetic |

### Outcome distribution

| Outcome | Records | Share |
|---|---:|---:|
| Non-diabetic (`0`) | 500 | 65.10% |
| Diabetic (`1`) | 268 | 34.90% |
| **Total** | **768** | **100%** |

### Data quality and preprocessing

Zero values in several measurement columns were treated as invalid or missing values for this analysis:

| Feature | Zero values identified |
|---|---:|
| Glucose | 5 |
| BloodPressure | 35 |
| SkinThickness | 227 |
| Insulin | 374 |
| BMI | 11 |

All **768 records were retained**.

Preprocessing differs by analytical task:

- **K-Means:** the affected zero values are treated as missing, missing values are median-imputed, and the eight numeric input features are standardised.
- **Apriori:** numeric features are converted into categorical bins. Missing categorical values are omitted from transactions rather than median-imputed.
- **Outcome handling:** `Outcome` is excluded from the K-Means input features. It is used to split the records for class-specific Apriori analysis and is mapped to `Diabetic` / `Non-Diabetic` for cluster-specific transactions.

The categorical bins are based on the dataset's quantile distributions. They represent relative categories within this dataset, **not clinical thresholds**.

## Methodology

### 1. Exploratory data analysis and preprocessing

The dataset was inspected to understand feature distributions, outcome balance, zero values, and missingness. Invalid zero measurements in the affected columns were converted to missing values. The records were retained rather than removed.

### 2. K-Means clustering

K-Means was applied using the following eight input features:

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

`Outcome` was excluded from the clustering inputs to avoid using the known outcome label to form the clusters.

Median imputation and standardisation were applied before fitting K-Means.

#### Selecting the number of clusters

The following silhouette scores were observed:

| Number of clusters (`K`) | Silhouette score |
|---:|---:|
| 2 | 0.1963 |
| 3 | 0.1950 |
| 4 | 0.1898 |

Although `K=2` produced the highest silhouette score among these evaluated values, **`K=3` was retained as the working solution** to support a more detailed three-segment exploratory analysis.

The silhouette scores are relatively low. Therefore, the clusters should be interpreted as exploratory segments, not as evidence of clearly separated natural patient groups.

#### Cluster sizes

| Cluster | Records | Share |
|---:|---:|---:|
| 0 | 248 | 32.29% |
| 1 | 335 | 43.62% |
| 2 | 185 | 24.09% |
| **Total** | **768** | **100%** |

#### Outcome distribution by cluster

| Cluster | Non-diabetic | Diabetic | Diabetic share within cluster |
|---:|---:|---:|---:|
| 0 | 120 | 128 | 51.61% |
| 1 | 291 | 44 | 13.13% |
| 2 | 89 | 96 | 51.89% |

Cluster 1 has a larger proportion of non-diabetic records than Clusters 0 and 2. Clusters 0 and 2 have approximately balanced outcome distributions, with slightly more diabetic records.

These percentages describe the records in this dataset. They do not establish clinical risk or predictive performance.

### 3. Class-specific Apriori analysis

Apriori was applied separately to the diabetic and non-diabetic subsets.

The eight categorical feature columns were used to create transactions. The `Outcome` label was used to split the records into the two groups and was **not included as an item** in these class-specific transactions.

| Analysis group | Transactions | Frequent itemsets | Association rules |
|---|---:|---:|---:|
| Diabetic | 268 | 151 | 208 |
| Non-diabetic | 500 | 140 | 270 |

The resulting directional rules were compared:

| Rule comparison | Number of rules |
|---|---:|
| Common to both groups | 10 |
| Diabetic-only | 198 |
| Non-diabetic-only | 260 |

For the 10 common rules:

- Support was higher in the diabetic group for all 10 rules.
- Lift was higher in the non-diabetic group for all 10 rules.
- Confidence was higher in each group for five rules.

These comparisons describe the mined rules in the observed dataset. They should not be interpreted as causal or clinical findings.

### 4. Cluster-specific Apriori analysis

After the K-Means assignments were aligned with the original dataset records, Apriori was applied independently within each of the three clusters.

For this analysis, transactions included the eight categorical feature columns and the mapped `Outcome_category` item. As a result, rules containing an outcome item describe associations with the **already-known outcome label** within that cluster. They are not independent predictions.

The same thresholds were used for each cluster:

| Parameter | Value |
|---|---:|
| Minimum support | 0.05 |
| Minimum confidence | 0.60 |
| Minimum lift | 1.00 |
| Maximum itemset length | 5 |

#### Cluster-specific results

| Cluster | Transactions | Frequent itemsets | Association rules |
|---:|---:|---:|---:|
| 0 | 248 | 445 | 831 |
| 1 | 335 | 718 | 1,946 |
| 2 | 185 | 591 | 983 |
| **Total** | **768** | **1,754** | **3,760** |

Cluster 1 produced the largest number of extracted rules. A larger rule count does not necessarily indicate stronger or more useful associations. Rule counts are affected by group size and the frequency distribution of items.

## Key findings

The combined analysis produced the following descriptive findings:

- **Three-cluster segmentation:** the selected K-Means solution contained 248, 335, and 185 records in Clusters 0, 1, and 2, respectively.
- **Different outcome compositions:** Cluster 1 had a 13.13% diabetic share, while Clusters 0 and 2 had diabetic shares of 51.61% and 51.89%.
- **Class-specific rules:** the separate diabetic and non-diabetic analyses produced 10 common rules, 198 diabetic-only rules, and 260 non-diabetic-only rules.
- **Cluster-specific rule mining:** the three clusters produced 1,754 frequent itemsets and 3,760 association rules in total.
- **Different rule-metric distributions:** in the generated comparison visualisation, Cluster 1 had the highest typical support, Cluster 0 the highest typical confidence, and Cluster 2 the highest typical lift.

The metric comparisons describe distributions of extracted rules. They are not measures of model accuracy, clinical usefulness, or predictive performance.

## Association-rule metrics

The analysis compares three standard Apriori metrics:

- **Support:** the proportion of transactions containing the items in a rule.
- **Confidence:** how often the consequent occurs among transactions containing the antecedent.
- **Lift:** the observed co-occurrence compared with the co-occurrence expected if the antecedent and consequent were independent. A lift greater than 1 indicates a positive association relative to that baseline.

A high value for one metric does not automatically make a rule useful. Support, confidence, and lift should be considered together with the rule's items and the number of transactions in its group.

## Visualisations

The following figures are identified in the current project analysis:

| Visualisation | What it shows |
|---|---|
| `cluster_sizes.png` | Number of records assigned to each K-Means cluster |
| `diabetes_distribution_by_cluster.png` | Diabetic and non-diabetic counts within each cluster |
| `support_confidence_all_clusters.png` | Rules plotted by support and confidence, with cluster colours and lift represented by point size |
| `cluster_rule_metrics_comparison.png` | Support, confidence, and lift distributions compared across clusters |

If these image files are in the repository root, GitHub can display them directly with:

### Cluster sizes

![Number of records in each K-Means cluster](cluster_sizes.png)

### Diabetes outcome distribution by cluster

![Diabetes outcome distribution across K-Means clusters](diabetes_distribution_by_cluster.png)

### Association rules across clusters

![Association rules plotted by support and confidence](support_confidence_all_clusters.png)

### Rule-metric comparison

![Support, confidence, and lift distributions across clusters](cluster_rule_metrics_comparison.png)

## Technologies

- **Python**
- **pandas** — data manipulation
- **NumPy** — numerical operations
- **Matplotlib** — visualisation
- **scikit-learn** — imputation, standardisation, K-Means, and silhouette scoring
- **apyori** — Apriori association-rule mining
- **Jupyter Notebook / VS Code** — development environment

## Project structure

The following is the intended high-level organisation reflected in the project workflow. Some generated files and folders may differ in the current repository:

```text
Apriori-Diabetic Prognosis/
│
├── Data/
│   ├── Original/
│   ├── Processed/
│   ├── common/
│   │   └── cleaned_data.csv
│   ├── k-means/
│   │   ├── kmeans_imputed.csv
│   │   ├── kmeans_scaled.csv
│   │   ├── kmeans_outcome.csv
│   │   └── kmeans_cluster_assignments.csv
│   └── Apriori/
│       ├── diabetic_association_rules.csv
│       ├── non_diabetic_association_rules.csv
│       ├── common_rules_comparison.csv
│       ├── cluster_0_association_rules.csv
│       ├── cluster_1_association_rules.csv
│       ├── cluster_2_association_rules.csv
│       ├── all_cluster_association_rules.csv
│       ├── cluster_0_frequent_itemsets.csv
│       ├── cluster_1_frequent_itemsets.csv
│       ├── cluster_2_frequent_itemsets.csv
│       └── all_cluster_frequent_itemsets.csv
│
├── notebooks/
│   ├── EDA and preprocessing
│   ├── K-Means analysis
│   ├── Apriori analysis
│   └── Combined_Analysis_Visualizations.py
│
├── Results/
│
├── cluster_sizes.png
├── diabetes_distribution_by_cluster.png
├── support_confidence_all_clusters.png
├── cluster_rule_metrics_comparison.png
└── README.md
```

## Reproducing the analysis

The documented workflow is:

1. Obtain the Pima Indians Diabetes dataset and place the original data in the project's original-data location.
2. Run the data inspection, cleaning, and exploratory analysis steps.
3. Generate the cleaned dataset and the imputed and scaled data for K-Means.
4. Fit K-Means using the selected three-cluster configuration. Save cluster assignments with their original record indices.
5. Generate categorical bins and run the class-specific Apriori analysis.
6. Merge the cluster assignments with the categorical records using the original record index.
7. Run Apriori separately for each cluster using the documented thresholds.
8. Export the cluster-specific and combined frequent itemsets and association rules.
9. Run `Combined_Analysis_Visualizations.py` to generate the combined-analysis figures.

### Install dependencies

Create and activate a Python environment, then install the packages:

```bash
pip install pandas numpy matplotlib scikit-learn apyori jupyter
```

Run the scripts and notebooks in the order required by their data dependencies. The exact execution order should be confirmed against the files in the repository.

## Limitations and responsible interpretation

- The dataset contains 768 records and may not represent broader or current patient populations.
- Treating zero values as missing is a data-cleaning assumption for the affected measurements.
- The K-Means and Apriori workflows handle missing values differently: K-Means uses median imputation, while missing categorical values are omitted from Apriori transactions.
- Quantile-based categories are relative to this dataset. They are not medical reference ranges or diagnostic thresholds.
- K-Means is sensitive to preprocessing and the selected number of clusters. The evaluated silhouette scores are low, and `K=3` was selected for exploratory segmentation even though `K=2` scored slightly higher.
- Apriori identifies co-occurrence patterns. Association does not imply causation.
- Cluster-specific rules containing `Outcome_category` use the known outcome label as a transaction item. They are descriptive associations, not independently validated predictions.
- This workflow does not establish performance on an independent validation set or clinical validity.

**This project must not be used for medical diagnosis, treatment decisions, or clinical risk assessment.**

## Conclusion

This project combines K-Means clustering and Apriori association-rule mining to explore patterns in the Pima Indians Diabetes dataset. K-Means produced three exploratory segments with different observed outcome compositions. Class-specific Apriori analysis identified shared and group-specific rules, while cluster-specific analysis generated 3,760 association rules and 1,754 frequent itemsets across the three clusters.

The distributions of rule metrics differed across clusters: Cluster 1 had the highest typical support, Cluster 0 the highest typical confidence, and Cluster 2 the highest typical lift. Overall, the project demonstrates a workflow for segmenting records before exploring within-segment associations, while keeping the findings descriptive and appropriately cautious.
