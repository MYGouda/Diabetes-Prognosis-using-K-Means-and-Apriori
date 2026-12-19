#importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#load Data
df=pd.read_csv(r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\diabetes.csv")

df.info()
print(df.describe())

print(df.isnull().sum())
print(df.duplicated().sum())

medical_cols=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']

print((df[medical_cols]==0).sum())

outcome_counts= df['Outcome'].value_counts().sort_index()

print(outcome_counts)

sns.countplot(data=df, x='Outcome')
plt.title('Distribution of Diabetic outcome')
plt.xlabel('Diabetic outcome')
plt.ylabel('count of each category')
plt.savefig('Distribution of Diabetic outcome.png')
plt.show()

#Investigate zero values for diabetic and non-diabetic patients
zero_analysis= pd.DataFrame({
    'Total_zeros':(df[medical_cols]==0).sum(),
    'Non_Diabetic_zero': (df[df['Outcome']==0][medical_cols]==0).sum() ,
    'Diabetic_Zero': (df[df['Outcome']==1][medical_cols]==0).sum()
})

print(zero_analysis)

features= features = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]

df[features].hist(
    figsize=(15,8),
    bins=12,
)
plt.suptitle('Distribution of features', fontsize=12)
plt.tight_layout()
plt.savefig('Distribution of features.png')
plt.show()

#Investigate Outliers
fig, axes= plt.subplots(2, 4, figsize=(16,9))
for ax, col in zip(axes.flatten(), features):
    sns.boxplot(
        y=df[col],
        ax=ax
    )
    ax.set_title(col)

plt.suptitle('Diabetic features analysis', fontsize=16)
plt.tight_layout()
plt.show()


#Correlation heatmap
plt.figure(figsize=(12, 8))

correlation_matrix = df.corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)

plt.title('Feature Correlation Matrix')

plt.tight_layout()
plt.show()