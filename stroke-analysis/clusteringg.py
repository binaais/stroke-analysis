import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df=pd.read_csv('stroke-data.csv')
df_cl=df.dropna().copy() #drop rows with na
numf=['age','avg_glucose_level','bmi'] #for kmeans numerical features are needed
x=df_cl[numf]
#kmean on data before preprocessing
kmeans=KMeans(n_clusters=4,random_state=42)
df_cl['cluster']=kmeans.fit_predict(x) #predicting
plt.figure(figsize=(12, 5)) #plotting of clustering before preprocessing
plt.subplot(1, 2, 1)
plt.scatter(df_cl['age'], df_cl['avg_glucose_level'],c=df_cl['cluster'],cmap='viridis', s=30)
plt.xlabel('Age')
plt.ylabel('Avg Glucose Level')
plt.title('K-means clustering before preprocessing')
plt.grid(True)

scaler=StandardScaler() #preprocessing using standard scaler
xs=scaler.fit_transform(x)
#kmeans on preprocessed data
kmeanss=KMeans(n_clusters=4,random_state=42)
df_cl['cluster_preprocessed']=kmeanss.fit_predict(xs)
#plotting clustering on preprocessed data
plt.subplot(1, 2, 2)
plt.scatter(df_cl['age'], df_cl['avg_glucose_level'], c=df_cl['cluster_preprocessed'], cmap='plasma', s=30)
plt.xlabel('Age')
plt.ylabel('Avg Glucose Level')
plt.title('K-means clustering with preproccesed data')
plt.grid(True)
plt.tight_layout()
plt.show(block=False)