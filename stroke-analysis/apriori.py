import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

df=pd.read_csv('stroke-data.csv')
df_cl=df.dropna().copy() #drp rows with na 
#categorizing continues features
df_cl['age_group']=pd.cut(df_cl['age'],bins=[0,40,60,120],labels=['age<40','age40-60','age>60'])
df_cl['glucose_level'] = pd.cut(df_cl['avg_glucose_level'],bins=[0,140,200,np.inf],labels=['normal_glucose', 'elevated_glucose', 'high_glucose'])
df_cl['bmi_group'] = pd.cut(df_cl['bmi'], bins=[0,18.5, 25,30,np.inf],labels=['underweight','normal_weight','overweight','obese'])
#encoding transactions needed for algorihtm
def encode_transaction(row):
    return [
        f"gender={row['gender']}",f"hypertension={row['hypertension']}",
        f"heart_disease={row['heart_disease']}",f"ever_married={row['ever_married']}",
        f"work_type={row['work_type']}",f"Residence_type={row['Residence_type']}",
        f"smoking_status={row['smoking_status']}",f"age_group={row['age_group']}",
        f"glucose_level={row['glucose_level']}",f"bmi_group={row['bmi_group']}",
        f"stroke={row['stroke']}"
    ]
transactions = df_cl.apply(encode_transaction, axis=1).tolist()
#encoding
te=TransactionEncoder()
teA=te.fit(transactions).transform(transactions)
df_enc=pd.DataFrame(teA,columns=te.columns_)
#runing apriori
freq_is=apriori(df_enc,min_support=0.005,use_colnames=True)#frequent itemsets
rules=association_rules(freq_is,metric='confidence',min_threshold=0.1) #this is where the rules generate
srules=rules[rules['consequents'].apply(lambda x: 'stroke=1' in x)] #stroke rules
print("'stroke=1' in encoded columns:", 'stroke=1' in df_enc.columns)
print("Number of transactions with stroke=1:", df_enc['stroke=1'].sum())
srules = srules[srules['lift'] > 1]
print(srules[['antecedents','consequents','support','confidence','lift']])
toprule=srules.sort_values(by='lift',ascending=False).head(10) #printing top 10 rules
labels=toprule['antecedents'].apply(lambda x: ', '.join(list(x)))  # convert frozenset to string
lifts=toprule['lift']
confidences=toprule['confidence']
#plotting of barchart of lift
plt.figure(figsize=(18, 12))
bars = plt.barh(labels, lifts, color='blue')
plt.xlabel('Lift')
plt.title('Top 10 AR Predicting Stroke=1 by Lift')
plt.gca().invert_yaxis()  #highest lift on top
plt.grid(axis='x')
#annotate bars with confidence values
for bar, conf in zip(bars, confidences):
    plt.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,f'Conf: {conf:.2f}', va='center')
plt.tight_layout()
plt.show()


