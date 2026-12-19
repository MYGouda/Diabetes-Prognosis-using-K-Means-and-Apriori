import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from apyori import apriori

#Load the Apriori dataset
data= pd.read_csv(r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\common\cleaned_data.csv')

X_appriori= data.copy()
print(X_appriori.shape)
print(X_appriori.head())
print(X_appriori.isnull().sum())
print(X_appriori['Outcome'].value_counts())

#Discretisation
apriori_dataset= X_appriori.copy()

#Separate the dataset using the actual diabetes labels

diabetic_dataset= apriori_dataset[apriori_dataset['Outcome']==1].copy()
non_diabetic_dataset= apriori_dataset[apriori_dataset['Outcome']==0].copy()

#Display dataset sizes

print("Original dataset:", apriori_dataset.shape)
print("Diabetic dataset:", diabetic_dataset.shape)
print("Non-Diabetic dataset:", non_diabetic_dataset.shape)

##Discretise Glucose into three quantile-based categories
# apriori_dataset['Glucose_Category'], glucose_edges=pd.qcut(
#     apriori_dataset['Glucose'],
#     q=3,
#     labels=['low','medium','high'],
#     retbins=True,
#     duplicates='drop'
# )

# #Display bins
# print(f'Glucose edges: \n {glucose_edges}')

# #Display Glucose Categories
# print(f'Glucose Categoris: \n {apriori_dataset["Glucose_Category"].value_counts().sort_index()}')

# #Display missing values
# print(f'Missing values: \n {apriori_dataset["Glucose_Category"].isnull().sum()}')

# #Inspect original and categorised values
# print('Comparison\n')
# print(apriori_dataset[["Glucose",'Glucose_Category']].head())
#################################################
def discrete_function(data,feature,q=3):
    binned, edges=pd.qcut(
        data[feature],
        q=q,
        retbins=True,
        duplicates='drop'
    )

    bins=len(binned.cat.categories)

    if bins == 3:
        labels=['low','medium','high']
    elif bins==2:
        labels=['low','high']
    else:
        labels=['medium']

    binned=binned.cat.rename_categories(labels)

    return binned,edges

numerical_features=[
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]

bin_edges={}

for feature in numerical_features:
    category_column= feature + '_category'

    apriori_dataset[category_column], feature_edge= discrete_function(apriori_dataset,feature)

    bin_edges[feature]=feature_edge

    print('\n=== features ====\n')
    print(apriori_dataset[category_column].value_counts().sort_index())

apriori_dataset['Pregnancies_category']= pd.cut(
    apriori_dataset['Pregnancies'],
    bins=[-1,0,2,5,np.inf],
    labels=['None','low','medium','high']
)

print(apriori_dataset['Pregnancies_category'].value_counts().sort_index())

apriori_dataset['Outcome_category']= apriori_dataset['Outcome'].map({
    1: 'Diabetic',
    0: 'Non-Diabetic'
})
print(apriori_dataset['Outcome_category'].value_counts())

print(apriori_dataset.columns.to_list())

categorical_columns = [
    'Pregnancies_category',
    'Glucose_category',
    'BloodPressure_category',
    'SkinThickness_category',
    'Insulin_category',
    'BMI_category',
    'DiabetesPedigreeFunction_category',
    'Age_category'
]

apriori_categorical = apriori_dataset[categorical_columns].copy()

# Separate categorical data into two groups

diabetic_categorical = apriori_categorical[
    apriori_dataset['Outcome'] == 1
].copy()

non_diabetic_categorical = apriori_categorical[
    apriori_dataset['Outcome'] == 0
].copy()

# Check the results

print("Diabetic categorical:", diabetic_categorical.shape)
print("Non-Diabetic categorical:", non_diabetic_categorical.shape)

print("\nDiabetic sample:")
print(diabetic_categorical.head())

print("\nNon-Diabetic sample:")
print(non_diabetic_categorical.head())

# print(apriori_categorical.head())
# print("Shape:", apriori_categorical.shape)

# print(apriori_dataset.columns.tolist())

# print("Shape:", apriori_categorical.shape)
# print("Columns:", apriori_categorical.columns.tolist())
# print(apriori_categorical.head())
# #Convert patient records into transactions

#create transactions

diabetic_transactions=[]

for _, row in diabetic_categorical.iterrows():
    transaction=[]
    for column, value in row.items():
        if pd.notna(value):
            transaction.append(f'{column}_{value}')

    diabetic_transactions.append(transaction)


non_diabetic_transactions=[]

for _, row in non_diabetic_categorical.iterrows():
    transaction=[]
    for column, value in row.items():
        if pd.notna(value):
            transaction.append(f'{column}_{value}')

    non_diabetic_transactions.append(transaction)

print("Diabetic transactions:", len(diabetic_transactions))
print("Non-Diabetic transactions:", len(non_diabetic_transactions))

print("\nFirst 3 Diabetic transactions:")
for transaction in diabetic_transactions[:3]:
    print(transaction)

print("\nFirst 3 Non-Diabetic transactions:")
for transaction in non_diabetic_transactions[:3]:
    print(transaction)

print("\nEmpty Diabetic transactions:",
      sum(len(t) == 0 for t in diabetic_transactions))

print("Empty Non-Diabetic transactions:",
      sum(len(t) == 0 for t in non_diabetic_transactions))

#Apriori Model

Diabetic_appriori= list(apriori(
    transactions=diabetic_transactions,
    min_support=0.05,
    min_confidence=0.6,
    min_lift=1,
    max_length=5))

No_Diabetic_appriori=list(apriori(
    transactions=non_diabetic_transactions,
    min_support=0.05,
    min_confidence=0.6,
    min_lift=1,
    max_length=5))

# Display results
print("Diabetic frequent itemsets:", len(Diabetic_appriori))
print("Non-Diabetic frequent itemsets:", len(No_Diabetic_appriori))

print('Diabetic transactions')
for items in Diabetic_appriori[:10]:
    print(
        'items: ', items.items,
        '|Support: ', round(items.support,4)
    )

print('Non-Diabetic transactions')
for items in No_Diabetic_appriori[:10]:
    print(
        'items: ', items.items,
        '|Support: ', round(items.support,4)
    )


def extract_rules(frequent_itemsets):
    rules= []

    for itemset in frequent_itemsets:
        for rule in itemset.ordered_statistics:
            if rule.items_base and rule.items_add:
                rules.append(
                   {'Antecedents': list(rule.items_base),
                    'Consequents': list(rule.items_add),
                    'Support': itemset.support,
                    'Confidence': rule.confidence,
                    'Lift': rule.lift}
                ) 
    rules_df= pd.DataFrame(rules)

    if not rules_df.empty:
        rules_df=rules_df.sort_values(
            by=['Lift','Confidence'],
            ascending=False
        ).reset_index(drop= True)

    return rules_df

#Diabetic association rules
Diabetic_rules= extract_rules(Diabetic_appriori)

#Non-Diabetic association rules
NonDiabetic_rules= extract_rules(No_Diabetic_appriori)

# print("Diabetic association rules:", len(Diabetic_rules))
# print("Non-Diabetic association rules:", len(NonDiabetic_rules))

# print("\n========== DIABETIC RULES ==========")
# print(Diabetic_rules.head(10).to_string(index=False))

# print("\n========== NON-DIABETIC RULES ==========")
# print(NonDiabetic_rules.head(10).to_string(index=False))

#Prepare the rule comparison
diabetic_rules_export = Diabetic_rules.copy()
non_diabetic_rules_export = NonDiabetic_rules.copy()

for df in [diabetic_rules_export, non_diabetic_rules_export]:
    df['Antecedents']= df['Antecedents'].apply(
        lambda x: 'AND '.join(x)
    )
    df['Consequents']=df['Consequents'].apply(
        lambda x: 'AND '.join(x)
    )

    diabetic_rules_export.to_csv(
     r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\diabetic_association_rules.csv',
    index=False
)

non_diabetic_rules_export.to_csv(
     r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\'non_diabetic_association_rules.csv',
    index=False
)

def create_rule(row):
    antecedents= tuple(sorted(row['Antecedents']))
    consequents= tuple(sorted(row['Consequents']))

    return antecedents,consequents

Diabetic_rules['Rule_Key']= Diabetic_rules.apply(create_rule, axis=1)
NonDiabetic_rules['Rule_Key']= NonDiabetic_rules.apply(create_rule,axis=1)

Diabetic_keys= set(Diabetic_rules['Rule_Key'])
NonDiabetic_Keys= set(NonDiabetic_rules['Rule_Key'])

common_rules= Diabetic_keys.intersection(NonDiabetic_Keys)

diabetic_only = Diabetic_keys - NonDiabetic_Keys

non_diabetic_only = NonDiabetic_Keys - Diabetic_keys

#Display results
print("========== RULE COMPARISON ==========")

print("Diabetic rules:", len(Diabetic_keys))
print("Non-Diabetic rules:", len(NonDiabetic_Keys))
print("Common rules:", len(common_rules))
print("Diabetic-only rules:", len(diabetic_only))
print("Non-Diabetic-only rules:", len(non_diabetic_only))

#Extract common rules from both groups
diabetic_common = Diabetic_rules[
    Diabetic_rules['Rule_Key'].isin(common_rules)
].copy()

non_diabetic_common = NonDiabetic_rules[
    NonDiabetic_rules['Rule_Key'].isin(common_rules)
].copy()

# Keep only the required columns
diabetic_common = diabetic_common[
    ['Rule_Key', 'Antecedents', 'Consequents',
     'Support', 'Confidence', 'Lift']
]

non_diabetic_common = non_diabetic_common[
    ['Rule_Key', 'Support', 'Confidence', 'Lift']
]

# Merge both groups using the same rule key
common_comparison = diabetic_common.merge(
    non_diabetic_common,
    on='Rule_Key',
    suffixes=('_Diabetic', '_NonDiabetic')
)

# Calculate metric differences
common_comparison['Lift_Difference'] = (
    common_comparison['Lift_Diabetic']
    - common_comparison['Lift_NonDiabetic']
)

common_comparison['Confidence_Difference'] = (
    common_comparison['Confidence_Diabetic']
    - common_comparison['Confidence_NonDiabetic']
)

common_comparison['Support_Difference'] = (
    common_comparison['Support_Diabetic']
    - common_comparison['Support_NonDiabetic']
)

# Display comparison
print("Common rules comparison:")
print(common_comparison.to_string(index=False))

common_comparison.to_csv(
     r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\common_rules_comparison.csv',
    index=False
)

k_means_assignments= pd.read_csv(r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_cluster_assignments.csv')
print(k_means_assignments.head())

combined_data=apriori_categorical.copy()

combined_data['Original_Index']=combined_data.index

combined_data=combined_data.merge(
    k_means_assignments,
    how='left',
    on='Original_Index',
    validate='one_to_one'
)

print("Combined dataset shape:", combined_data.shape)

print("\nMissing cluster assignments:")
print(combined_data['Cluster'].isna().sum())

print("\nCluster distribution:")
print(combined_data['Cluster'].value_counts().sort_index())

print("\nCluster and Outcome distribution:")

combined_data['Outcome'] = apriori_dataset['Outcome'].values

print(pd.crosstab(
    combined_data['Cluster'],
    combined_data['Outcome']
))

combined_data['Outcome_category']= combined_data['Outcome'].map({
    1: 'Diabetic',
    0: 'Non_Diabetic'
})

cluster_colums=categorical_columns+ ['Outcome_category']

cluster_appriori_data=combined_data[cluster_colums+['Cluster']].copy()

print("Cluster Apriori dataset shape:", cluster_appriori_data.shape)
print("\nColumns:")
print(cluster_appriori_data.columns.tolist())

print("\nMissing values:")
print(cluster_appriori_data.isnull().sum())

cluster_transactions={}

for cluster in sorted(cluster_appriori_data['Cluster'].unique()):
    cluster_data=cluster_appriori_data[cluster_appriori_data['Cluster']==cluster]

    transactions=[]

    for _,row in cluster_data[cluster_colums].iterrows():
        transaction=[]

        for col, value in row.items():
            if pd.notna(value):
                transaction.append(f'{col}_{value}')

        transactions.append(transaction)

    cluster_transactions[cluster]=transactions

for cluster, transactions in cluster_transactions.items():

    print(f"\n========== CLUSTER {cluster} ==========")

    print("Number of transactions:", len(transactions))

    print("\nFirst 3 transactions:")

    for transaction in transactions[:3]:
        print(transaction)

    print(
        "\nEmpty transactions:",
        sum(len(t) == 0 for t in transactions)
    )

cluster_itemsets={}

for cluster, transactions in cluster_transactions.items():
    frequent_itemset=list(apriori(
        transactions=transactions,
        min_support=0.05,
        min_confidence=0.6,
        min_lift=1,
        max_length=5
    ))

    cluster_itemsets[cluster]=frequent_itemset

    print(f"\n========== CLUSTER {cluster} ==========")

    print("Transactions:", len(transactions))
    print("Frequent itemsets:", len(frequent_itemset))

    print("\nFirst 10 frequent itemsets:")

    for itemset in frequent_itemset[:10]:
        print(
            "Items:", itemset.items,
            "| Support:", round(itemset.support, 4)
        )

cluster_rules={}

for cluster, frequent_itemset in cluster_itemsets.items():
    rules_df= extract_rules(frequent_itemset)

    cluster_rules[cluster]=rules_df

    print(f"\n========== CLUSTER {cluster} ==========")
    print("Number of association rules:", len(rules_df))

    print("\nTop 10 rules:")

    print(
        rules_df[
            ['Antecedents', 'Consequents',
             'Support', 'Confidence', 'Lift']
        ].head(10).to_string(index=False)
    )

#Export the combined results

all_cluster_rules=[]

for cluster,rules_df in cluster_rules.items():
    export_df=rules_df.copy()

    export_df['Antecedents']=export_df['Antecedents'].apply(
        lambda x: ' AND '.join(x)
    )

    export_df['Consequents']=export_df['Consequents'].apply(
        lambda x: ' AND '.join(x)
    )

    export_df['Cluster']= cluster

    export_df.to_csv(
        rf'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\cluster_{cluster}_association_rules.csv',
        index=False
    )

    all_cluster_rules.append(export_df)

    combined_cluster_rules = pd.concat(
    all_cluster_rules,
    ignore_index=True
)

combined_cluster_rules.to_csv(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\all_cluster_association_rules.csv',
    index=False
)

print("Export completed.")
print("Total exported rules:", len(combined_cluster_rules))


all_cluster_itemsets = []

for cluster, frequent_itemsets in cluster_itemsets.items():

    itemset_rows = []

    for itemset in frequent_itemsets:
        itemset_rows.append({
            'Cluster': cluster,
            'Items': ' AND '.join(sorted(itemset.items)),
            'Support': itemset.support
        })

    cluster_itemsets_df = pd.DataFrame(itemset_rows)

    cluster_itemsets_df.to_csv(
        rf'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\cluster_{cluster}_frequent_itemsets.csv',
        index=False
    )

    all_cluster_itemsets.append(cluster_itemsets_df)


combined_itemsets = pd.concat(
    all_cluster_itemsets,
    ignore_index=True
)

combined_itemsets.to_csv(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\all_cluster_frequent_itemsets.csv',
    index=False
)

print("Frequent itemsets exported successfully.")
print("Total frequent itemsets:", len(combined_itemsets))

rules_df = pd.read_csv(
   r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\all_cluster_association_rules.csv'
)

itemsets_df = pd.read_csv(
   r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\all_cluster_frequent_itemsets.csv'
)

print("Rules shape:", rules_df.shape)
print("Itemsets shape:", itemsets_df.shape)

print("\nRules per cluster:")
print(rules_df['Cluster'].value_counts().sort_index())

print("\nItemsets per cluster:")
print(itemsets_df['Cluster'].value_counts().sort_index())

rules_df = pd.read_csv(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\all_cluster_association_rules.csv'
)

itemsets_df = pd.read_csv(
   r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\Apriori\all_cluster_frequent_itemsets.csv'
)

# Cluster sizes
cluster_sizes = pd.Series({
    0: 248,
    1: 335,
    2: 185
})

# Plot
plt.figure(figsize=(8, 5))

bars = plt.bar(
    cluster_sizes.index.astype(str),
    cluster_sizes.values
)

plt.title('Patient Distribution Across K-Means Clusters')
plt.xlabel('Cluster')
plt.ylabel('Number of Patients')
plt.grid(axis='y', alpha=0.3)

# Add counts above bars
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(int(height)),
        ha='center',
        va='bottom'
    )

plt.tight_layout()

plt.savefig(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\cluster_sizes.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

cleaned_data = pd.read_csv(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\common\cleaned_data.csv'
)

cluster_assignments = pd.read_csv(
   r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_cluster_assignments.csv'
)

# Preserve original row indices for correct merging
cleaned_data['Original_Index'] = cleaned_data.index

combined_data = cleaned_data.merge(
    cluster_assignments,
    on='Original_Index',
    how='inner'
)

# Map outcome labels
combined_data['Outcome_category'] = combined_data['Outcome'].map({
    0: 'Non-Diabetic',
    1: 'Diabetic'
})

# Count outcomes within each cluster
outcome_counts = pd.crosstab(
    combined_data['Cluster'],
    combined_data['Outcome_category']
)

print(outcome_counts)

# Stacked bar chart
ax = outcome_counts[
    ['Non-Diabetic', 'Diabetic']
].plot(
    kind='bar',
    stacked=True,
    figsize=(9, 6)
)

ax.set_title('Diabetes Distribution Across K-Means Clusters')
ax.set_xlabel('Cluster')
ax.set_ylabel('Number of Patients')
ax.legend(title='Outcome')
ax.grid(axis='y', alpha=0.3)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

plt.tight_layout()

plt.savefig(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\diabetes_distribution_by_cluster.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

rules_per_cluster = (
    rules_df['Cluster']
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    rules_per_cluster.index.astype(str),
    rules_per_cluster.values
)

plt.title('Association Rules Extracted per Cluster')
plt.xlabel('Cluster')
plt.ylabel('Number of Association Rules')
plt.grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f'{int(height):,}',
        ha='center',
        va='bottom'
    )

plt.tight_layout()

plt.savefig(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\association_rules_per_cluster.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

plt.figure(figsize=(11, 7))

cluster_colors = {
    0: 'blue',
    1: 'orange',
    2: 'green'
}

for cluster in sorted(rules_df['Cluster'].unique()):

    cluster_data = rules_df[
        rules_df['Cluster'] == cluster
    ]

    # Scale lift for bubble size
    bubble_sizes = cluster_data['Lift'] * 15

    plt.scatter(
        cluster_data['Support'],
        cluster_data['Confidence'],
        s=bubble_sizes,
        color=cluster_colors[cluster],
        alpha=0.45,
        label=f'Cluster {cluster}',
        edgecolors='none'
    )

plt.title('Support vs Confidence Across K-Means Clusters')
plt.xlabel('Support')
plt.ylabel('Confidence')

plt.legend(title='Clusters')
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\support_confidence_all_clusters.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


fig, axes = plt.subplots(1, 3, figsize=(16, 6))

metrics = ['Support', 'Confidence', 'Lift']

cluster_order = sorted(rules_df['Cluster'].unique())

for ax, metric in zip(axes, metrics):

    data = [
        rules_df.loc[
            rules_df['Cluster'] == cluster, metric
        ].dropna()
        for cluster in cluster_order
    ]

    ax.boxplot(
        data,
        tick_labels=[f'Cluster {c}' for c in cluster_order],
        showfliers=False
    )

    ax.set_title(f'{metric} Distribution')
    ax.set_xlabel('Cluster')
    ax.set_ylabel(metric)
    ax.grid(axis='y', alpha=0.3)

fig.suptitle(
    'Association Rule Metrics Across K-Means Clusters',
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\cluster_rule_metrics_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()
