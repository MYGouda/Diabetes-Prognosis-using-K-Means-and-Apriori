import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
# Load and inspect the original dataset

df=pd.read_csv(r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\original\diabetes.csv")

df.info()
df.describe()
print(df.shape)

medical_cols=[   'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI']

print((df[medical_cols]==0).sum())
# Identify and replace invalid zeros

cleaned_data= df.copy()
cleaned_data[medical_cols]=cleaned_data[medical_cols].replace(0, np.nan)
print(cleaned_data[medical_cols])

print((cleaned_data[medical_cols]==0).sum())

# Save common cleaned dataset
cleaned_data.to_csv(
    r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\common\cleaned_data.csv",
    index=False
)

print("Common cleaning completed.")
print(cleaned_data.shape)
# # Prepare the K-Means dataset
# features= [
#     'Pregnancies',
#     'Glucose',
#     'BloodPressure', 
#     'SkinThickness',
#     'Insulin',      
#     'BMI',  
#     'DiabetesPedigreeFunction',
#     "Age"]

# X_kmeans= cleaned_data[features].copy()
# print(X_kmeans.shape)
# # Impute missing values for K-Means
# imputer= SimpleImputer(strategy='median')
# X_kmeans_imputed=pd.DataFrame(imputer.fit_transform(X_kmeans), 
#                               columns= features,
#                               index=X_kmeans.index)
# print(X_kmeans_imputed.shape)
# print(X_kmeans_imputed.isnull().sum())

# # Scale K-Means features
# scaler= StandardScaler()
# kmean_scaled=pd.DataFrame(
#     scaler.fit_transform(X_kmeans_imputed),
#     columns= features,
#     index=X_kmeans_imputed.index
# )

# print(kmean_scaled.head())
# print(kmean_scaled.mean().round(2))
# print(kmean_scaled.std().round(2))

# # Prepare the Apriori dataset
# apriori_features= [
#     'Pregnancies',
#     'Glucose',
#     'BloodPressure', 
#     'SkinThickness',
#     'Insulin',      
#     'BMI',  
#     'DiabetesPedigreeFunction',
#     "Age",
#     "Outcome"]
# X_apriori= df[apriori_features].copy()
# print(X_apriori.head())
# print(X_apriori.shape)
# print(X_apriori.isnull().sum())

# print("Cleaned data - missing values:")
# print(data[medical_cols].isna().sum())

# print("\nCleaned data - data types:")
# print(data[medical_cols].dtypes)

# print("\nCleaned data - first 10 rows:")
# print(data[medical_cols].head(10))

# X_apriori = data[apriori_features].copy()

# print(X_apriori.isna().sum())


# # Discretise numerical features
# glucose_bins, glucose_edges= pd.qcut(
#     X_apriori['Glucose'],
#     q=3,
#     retbins=True,
#     duplicates='drop'
# )
# print(f'Glucose bins Counts:\n {glucose_bins.value_counts()}')
# print(glucose_bins.head(10))
# print("Glucose bin boundaries:", glucose_edges)

# #Visualize Glucose bins 
# plt.figure(figsize=(10,6))
# sns.histplot(data= X_apriori,
#              x= 'Glucose',
#              bins=30,
#              kde=True)
# for boundary in glucose_edges[1:-1]:
#     plt.axvline(
#         boundary,
#         linestyle='--',
#         label=f'Boundary: {boundary:.1f}'
#     )

# plt.title('Glucose Distribution with Quantile Boundaries')
# plt.ylabel('Frequency')
# plt.xlabel('Glucose')
# plt.legend()
# plt.show()

# #Count observations for each quantile
# plt.figure(figsize=(10,6))
# sns.countplot(data=X_apriori, 
#               x=glucose_bins,
#               color='steelblue')
# plt.title('Number of Patients per Glucose Quantile Bin')
# plt.xlabel('Glucose Quantile Bins')
# plt.ylabel('Number of Patients')
# plt.xticks(rotation=15)

# plt.show()

# #Distribution within each bin
# glucose_viuals= pd.DataFrame(
#     {'glucose':X_apriori['Glucose'],
#     'glucose_bins': glucose_bins}
# )
# plt.figure(figsize=(10,6))
# sns.boxplot(data=glucose_viuals, 
#             x='glucose_bins',
#             y='glucose')
# plt.title('Glucose Distribution Within Each Quantile Bin')
# plt.xlabel('Glucose Quantile Bins')
# plt.ylabel('Glucose')
# plt.xticks(rotation=15)
# plt.show()
# # Convert records into transactions


# # Validate and save both datasets