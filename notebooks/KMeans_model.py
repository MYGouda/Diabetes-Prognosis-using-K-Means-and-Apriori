#Load Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

#Load Dataset
X= pd.read_csv(r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_scaled.csv')

outcome= pd.read_csv(r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_outcome.csv')

print(f'X shape: {X.shape}')
print(f'outcome Shape: {outcome.shape}')
print(f'Nulls: {X.isnull().sum().sum()}')

#Calculate inertia and silhouette scores
k_values= range(2,11)

inertia_values=[]
silhouette_values=[]
for k in k_values:
    kmeans= KMeans(n_clusters=k, random_state=42, n_init= 10, init='k-means++')
    cluster_labels=kmeans.fit_predict(X)

    inertia_values.append(kmeans.inertia_)  #elbow method
    silhouette_values.append(silhouette_score(X,cluster_labels))  #silhouette score

#Evaluation results
results= pd.DataFrame({
    'K': list(k_values),
    'Inertia': inertia_values,
    'Silhouette_values': silhouette_values
})
print(results)

#Visualise the Elbow Method
plt.figure(figsize=(9,5))

plt.plot(results['K'], results['Inertia'], marker='o')
plt.title('Elbow Method')
plt.xlabel('K values')
plt.ylabel('Inertia values')
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.show()
#Visualise the Silhouette Score
plt.figure(figsize=(9,5))

plt.plot(results['K'], results['Silhouette_values'], marker='o')
plt.title('Silhouette_scores per each K')
plt.xlabel('K values')
plt.ylabel('Silhouette_scores')
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.show()

#AS per investigation most powerful K-Values are 2,3,4

candidate_results={}

for k in [2,3,4]:
    kmeans= KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels= kmeans.fit_predict(X)

    candidate_results[k]=labels

    print(f'K Results: {k}')
    print(pd.Series(labels).value_counts().sort_index())

# K Results: 2
# 0    351
# 1    417

# K Results: 3  best k value
# 0    248
# 1    335
# 2    185

# K Results: 4
# 0    184
# 1    309
# 2    233
# 3     42



#let's confirm which k value is the best regarding the original data

##Building the clusters

#Loading data
X_imputed= pd.read_csv(r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_imputed.csv')

print(X_imputed.shape)

#Compare Patients clusters
for k in [2,3,4]:
    data= X_imputed.copy()

    data['cluster']=candidate_results[k]
    print(f'====k:===={k}')
    cluster_profile=data.groupby('cluster').mean().round(2)

    print(cluster_profile)

#Compare Diabetic distribution
for k in [2,3,4]:
    comparison= pd.DataFrame({
        'Cluster':candidate_results[k],
        'Outcome': outcome.iloc[:,0]
    })

    print(f'====k:===={k}')
    print(pd.crosstab(
        comparison['Cluster'],
        comparison['Outcome'],
        normalize='index'
    ).round(3)*100)

#compare the average patient characteristics
for k in [2,3,4]:
    profile_data= X_imputed.copy()

    profile_data['Cluster']= candidate_results[k]

    print(f'====k:===={k}')
    print(profile_data.groupby('Cluster').mean().round(2))

#calculate the cluster sizes and diabetes counts in one table
for k in [2,3,4]:
    comparison= pd.DataFrame({
        'Cluster':candidate_results[k],
        'Outcome': outcome.iloc[:,0]
    })

    summary= comparison.groupby('Cluster').agg(
        patient_count=('Outcome','count'),
        Diabetic_count= ('Outcome','sum'),
        Diabetic_percentage= ('Outcome','mean')
    )

    summary['Diabetic_percentage']*=100

    print(f'====k:==={k}')
    print(summary.round(2))
# ====k:===2
#          patient_count  Diabetic_count  Diabetic_percentage
# Cluster                                                    
# 0                  351             195                55.56
# 1                  417              73                17.51
# ====k:===3     Best Choice
#          patient_count  Diabetic_count  Diabetic_percentage
# Cluster                                                    
# 0                  248             128                51.61
# 1                  335              44                13.13
# 2                  185              96                51.89
# ====k:===4
#          patient_count  Diabetic_count  Diabetic_percentage
# Cluster                                                    
# 0                  184              86                46.74
# 1                  309              40                12.94
# 2                  233             118                50.64
# 3                   42              24                57.14

#Train final K-means model
k_means= KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
Kmeans_labels= k_means.fit_predict(X)

#Save the model
joblib.dump(k_means, r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\K_means_model.pkl")

#Save Cluster information
cluster_results=pd.DataFrame({
    'Cluster':Kmeans_labels,
    'Outcome': outcome.iloc[:,0]
})

cluster_results.to_csv(r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_Cluster.csv",
    index=False)
print("Final K-Means model saved successfully.")

#Visualize the cluster Diabetic Distribution
comparison= pd.DataFrame({
        'Cluster':Kmeans_labels,
        'Outcome': outcome.iloc[:,0]
    })

distribution= pd.crosstab(
    comparison['Cluster'],
    comparison['Outcome'],
    normalize='index'
)*100

distribution.columns=['Non-Diabetic','Diabetic']

ax = distribution.plot(
    kind='bar',
    stacked=True,
    figsize=(9, 6),
    width=0.65
)

plt.title('Diabetes Distribution Across K-Means Clusters')
plt.xlabel('Cluster')
plt.ylabel('Percentage of Patients')
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.legend(title='Outcome')
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\diabetes_distribution_by_cluster.png',
    dpi=300,
    bbox_inches='tight'
)
plt.show()

kmeans_assignments = pd.DataFrame({
    'Original_Index': X.index,
    'Cluster': Kmeans_labels
})

print(kmeans_assignments.head(10))
print("\nShape:", kmeans_assignments.shape)
print("\nUnique indices:", kmeans_assignments['Original_Index'].nunique())

kmeans_assignments.to_csv(
    r'C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_cluster_assignments.csv',
    index=False
)

print(kmeans_assignments.head())