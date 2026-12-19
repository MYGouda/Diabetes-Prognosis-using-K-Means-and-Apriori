import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

#Load Dataset
data= pd.read_csv(r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\common\cleaned_data.csv")

print(data.shape)
print(data.isnull().sum())

# Prepare the K-Means dataset
features= [
    'Pregnancies',
    'Glucose',
    'BloodPressure', 
    'SkinThickness',
    'Insulin',      
    'BMI',  
    'DiabetesPedigreeFunction',
    "Age"]

X_kmeans= data[features].copy()
print(X_kmeans.shape)
# Impute missing values for K-Means
imputer= SimpleImputer(strategy='median')
X_kmeans_imputed=pd.DataFrame(imputer.fit_transform(X_kmeans), 
                              columns= features,
                              index=X_kmeans.index)
print(X_kmeans_imputed.shape)
print(X_kmeans_imputed.isnull().sum())

# Save imputed dataset
X_kmeans_imputed.to_csv(
    r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_imputed.csv",
    index=False
)

# Scale K-Means features
scaler= StandardScaler()
kmean_scaled=pd.DataFrame(
    scaler.fit_transform(X_kmeans_imputed),
    columns= features,
    index=X_kmeans_imputed.index
)

print(kmean_scaled.head())
print(kmean_scaled.mean().round(2))
print(kmean_scaled.std().round(2))

# Save scaled dataset
kmean_scaled.to_csv(
    r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_scaled.csv",
    index=False
)

# Save Outcome separately for cluster interpretation
data[['Outcome']].to_csv(
        r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\kmeans_outcome.csv",
    index=False
)

print("K-Means preprocessing completed.")
print("Imputed shape:", X_kmeans_imputed.shape)
print("Scaled shape:", kmean_scaled.shape)

#Saving imputer and scaler
joblib.dump(imputer, r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\imputer.pkl")
joblib.dump(scaler,r"C:\MyWorkingDir\Workingpython\Apriori-Diabetic Prognosis\Data\k-means\scaler.pkl")