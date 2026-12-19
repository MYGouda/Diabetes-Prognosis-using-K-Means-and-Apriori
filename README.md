# Diabetes Prognosis: K-Means Clustering and Apriori Association Rule Mining

## Project Overview

This project explores patterns in the Pima Indians Diabetes dataset by combining **K-Means clustering** with **Apriori association rule mining**.

The workflow has two complementary analytical parts:

1. **Class-specific Apriori analysis:** mines association rules separately for diabetic and non-diabetic records.
2. **Cluster-specific Apriori analysis:** segments patients using K-Means, then mines association rules independently within each cluster.

The aim is to explore how patient profiles and associations differ across groups. This is an exploratory data analysis project, **not a clinically validated diagnostic or prediction system**.

## Objectives

- Explore and prepare the diabetes dataset.
- Investigate the dataset's feature distributions and missing/invalid values.
- Apply K-Means to identify patient segments using the eight input features.
- Compare the resulting clusters using their patient characteristics and diabetes outcome distributions.
- Apply Apriori separately to diabetic and non-diabetic records.
- Apply Apriori within each K-Means cluster.
- Compare support, confidence and lift to interpret the discovered associations.

## Dataset

The project uses the Pima Indians Diabetes dataset, containing **768 records** and **9 columns**:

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
| Outcome | Diabetes outcome: 0 = non-diabetic, 1 = diabetic |

Outcome distribution:

| Outcome | Records |
|---|---:|
| Non-diabetic (0) | 500 |
| Diabetic (1) | 268 |
| **Total** | **768** |

### Data quality and preprocessing

In this dataset, zero values in several medical measurements were treated as invalid/missing values rather than genuine measurements:

| Feature | Zero values identified |
|---|---:|
| Glucose | 5 |
| BloodPressure | 35 |
| SkinThickness | 227 |
| Insulin | 374 |
| BMI | 11 |

The project preserves all 768 records.

The preprocessing differs by analytical task:

- **K-Means:** missing values are median-imputed, and the eight numeric input features are standardised before clustering.
- **Apriori:** numeric features are converted into categorical bins. Missing categorical values are omitted from transactions rather than median-imputed.
- **Outcome:** retained as the target label for class-specific analysis and mapped to `Diabetic` / `Non-Diabetic` for cluster-specific analysis. It is not included among the eight K-Means input features.

The categorical bins are based on the dataset's quantile distributions. They are **relative dataset categories, not clinical thresholds**.

## Methodology

### 1. Exploratory Data Analysis and cleaning

The dataset was inspected to understand feature distributions, outcome balance, zero values and missingness. Invalid zero measurements were converted to missing values for the affected features. The cleaned data was retained without dropping records.

### 2. K-Means clustering

K-Means was applied to the eight input features:

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

`Outcome` was excluded from clustering to avoid using the known outcome to create the segments.

Median imputation and standardisation were applied before fitting K-Means.

#### Selecting the number of clusters

The evaluated silhouette scores included:

| Number of clusters (K) | Silhouette score |
|---:|---:|
| 2 | 0.1963 |
| 3 | 0.1950 |
| 4 | 0.1898 |

K=2 produced a slightly higher silhouette score. **K=3 was retained as the working solution** to support a more detailed three-segment exploratory analysis. The silhouette values are relatively low, so the clusters should be interpreted as exploratory segments rather than clearly separated natural patient groups.

#### Cluster sizes

| Cluster | Number of patients | Percentage |
|---|---:|---:|
| 0 | 248 | 32.29% |
| 1 | 335 | 43.62% |
| 2 | 185 | 24.09% |
| **Total** | **768** | **100%** |

#### Cluster outcome distribution

| Cluster | Non-diabetic | Diabetic | Diabetic proportion |
|---|---:|---:|---:|
| 0 | 120 | 128 | 51.61% |
| 1 | 291 | 44 | 13.13% |
| 2 | 89 | 96 | 51.89% |

Cluster 1 contains a substantially larger proportion of non-diabetic records than Clusters 0 and 2. Clusters 0 and 2 have approximately balanced outcome distributions, with slightly more diabetic records.

These are descriptive proportions within the dataset and do not establish clinical risk.

### 3. Class-specific Apriori analysis

Apriori was first applied separately to the diabetic and non-diabetic subsets.

For this analysis, the eight categorical feature columns were used to create transactions. The `Outcome` label was used to split the records and was not included as an item in these class-specific transactions.

| Analysis group | Transactions | Frequent itemsets | Association rules |
|---|---:|---:|---:|
| Diabetic | 268 | 151 | 208 |
| Non-diabetic | 500 | 140 | 270 |

The directional rules were compared to identify rules common to both groups and rules found in only one group:

| Rule comparison | Number of rules |
|---|---:|
| Common rules | 10 |
| Diabetic-only rules | 198 |
| Non-diabetic-only rules | 260 |

For the 10 common rules, support was higher in the diabetic group for all 10, lift was higher in the non-diabetic group for all 10, and confidence was higher in each group for five rules. These comparisons describe the observed dataset and should not be interpreted as causal or clinical findings.

### 4. Cluster-specific Apriori analysis

After K-Means assignments were aligned with the original dataset records, Apriori was applied independently within each of the three clusters.

For this analysis, the transactions included the eight categorical feature columns and the mapped `Outcome_category` item. Consequently, rules containing an outcome item describe associations with the already-known outcome label within that cluster; they are not independent predictions.

The same Apriori thresholds were used for each cluster:

| Parameter | Value |
|---|---:|
| Minimum support | 0.05 |
| Minimum confidence | 0.60 |
| Minimum lift | 1.00 |
| Maximum itemset length | 5 |

#### Cluster-specific results

| Cluster | Transactions | Frequent itemsets | Association rules |
|---|---:|---:|---:|
| 0 | 248 | 445 | 831 |
| 1 | 335 | 718 | 1,946 |
| 2 | 185 | 591 | 983 |
| **Total** | **768** | **1,754** | **3,760** |

Cluster 1 produced the largest number of extracted rules. A larger rule count does not by itself mean that the associations are stronger or more important; the number of rules is affected by the cluster's size and item-frequency distributions.

#### Comparing rule metrics

The boxplot comparison of rule metrics showed different distributions across clusters. Based on the observed visualisation:

- **Support:** Cluster 1 had the highest typical value.
- **Confidence:** Cluster 0 had the highest typical value.
- **Lift:** Cluster 2 had the highest typical value.

This suggests that no single cluster had the highest typical value across all three measures. These are comparisons of the distributions of extracted rules, not measures of model accuracy or predictive performance.

## Association rule metrics

- **Support** measures the proportion of transactions containing the items in a rule.
- **Confidence** measures how often the consequent occurs among transactions containing the antecedent.
- **Lift** compares the observed co-occurrence with the co-occurrence expected if the antecedent and consequent were independent. A lift greater than 1 indicates a positive association relative to that baseline.

A high value for one metric does not automatically mean a rule is useful in every context. Support, confidence and lift should be considered together, along with the rule's items and the number of transactions in its group.

## Visualisations

The combined-analysis visualisations generated during the project are:

| File | Purpose |
|---|---|
| `cluster_sizes.png` | Number of records assigned to each K-Means cluster |
| `diabetes_distribution_by_cluster.png` | Diabetic and non-diabetic counts within each cluster |
| `support_confidence_all_clusters.png` | Association rules plotted by support and confidence, with cluster colours and lift represented by point size |
| `cluster_rule_metrics_comparison.png` | Support, confidence and lift distributions compared across clusters |

The visualisation files are saved in the project root directory in the current project layout.

## Project structure

The project uses the following structure (additional scripts and output files may be present):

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
│   ├── EDA and preprocessing notebooks/scripts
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
│
└── README.md
```

## Technologies and libraries

The project was developed in Python. The main tools and libraries used include:

- Python
- pandas
- NumPy
- Matplotlib
- scikit-learn (imputation, standardisation and K-Means)
- `apyori` (Apriori association rule mining)
- Jupyter Notebook / VS Code

## Reproducing the analysis

1. Obtain the Pima Indians Diabetes dataset and place the original data in the project's original-data location.
2. Run the data inspection, cleaning and exploratory analysis steps.
3. Generate the cleaned dataset and the K-Means imputed/scaled data.
4. Fit K-Means with the selected three-cluster configuration and save the cluster assignments with their original record indices.
5. Generate categorical bins and run the class-specific Apriori analysis.
6. Merge the cluster assignments with the categorical records using the original record index.
7. Run Apriori separately for each cluster using the thresholds documented above.
8. Export the cluster-specific and combined frequent itemsets and association rules.
9. Run `Combined_Analysis_Visualizations.py` to generate the combined-analysis figures.

Install the required packages in the active Python environment as needed:

```bash
pip install pandas numpy matplotlib scikit-learn apyori jupyter
```

The exact script and notebook execution order should follow the files in the repository.

## Limitations and responsible interpretation

- The dataset contains 768 records and may not represent broader or current patient populations.
- The zero-to-missing treatment is a data-cleaning assumption for the affected measurements.
- Median imputation is used for K-Means, while missing categorical values are omitted from Apriori transactions. The two analyses therefore do not use missing values in the same way.
- Quantile-based categories are relative to this dataset and are not medical reference ranges or diagnostic thresholds.
- K-Means is sensitive to preprocessing and the chosen number of clusters. The evaluated silhouette scores are low, and K=3 was selected for exploratory segmentation rather than because it achieved the highest silhouette score.
- Apriori identifies co-occurrence patterns. Association does not imply causation.
- Cluster-specific rules that contain `Outcome_category` use the known outcome label as an item. They are descriptive associations, not independently validated predictions.
- No independent validation set, clinical evaluation, or predictive-performance assessment is established by this association-rule workflow.

**This project is for educational and exploratory data analysis purposes only. It must not be used for medical diagnosis, treatment decisions or clinical risk assessment.**

## Conclusion

This project combines K-Means clustering and Apriori association rule mining to explore diabetes-related patterns in the Pima Indians Diabetes dataset. K-Means produced three exploratory patient segments with different outcome compositions. Class-specific Apriori analysis identified shared and group-specific rules, while cluster-specific Apriori analysis extracted 3,760 rules and 1,754 frequent itemsets across the three segments.

The metric distributions differed across clusters: Cluster 1 had the highest typical support, Cluster 0 the highest typical confidence, and Cluster 2 the highest typical lift. Together, these analyses demonstrate how clustering can be used to segment records before exploring within-segment associations, while keeping the interpretation descriptive and appropriately cautious.
