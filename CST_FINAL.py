#required
import os
import numpy as np
os.getcwd()
os.chdir("C:\\Users\\91931\\OneDrive\\Desktop\\Python 5")
import pandas as pd

#Data Collection
d=pd.read_csv("CST_FINAL.csv")

#data understanding
d.dtypes
d.columns
d.isnull().sum()

#Data Cleaning
#--Dropping the columns
d=d.drop(['Unnamed: 0','Unnamed: 1','Unnamed: 10'],axis=1)
d=d.drop('F_IN',axis=1)
d=d.drop('ACCOUNT_NB',axis=1)

#A_O_T
d['A_O_DT']=d['A_O_DT'].apply(lambda x:str(x))
d['A_O_DT']=d['A_O_DT'].apply(lambda x:x[-4:])
d['A_O_DT'] = pd.to_numeric(d['A_O_DT'], errors='coerce')

#Asset_level
d["ASSET_LEVEL"]=d["ASSET_LEVEL"].replace("?","T")
d["ASSET_LEVEL"].fillna("T",inplace=True)

#Education_level
d['EDUCATION_LEVEL'].median()
d['EDUCATION_LEVEL'].mean()
d['EDUCATION_LEVEL'].fillna(58,inplace=True)

A=['A1_LM', 'A2_LM','A3_LM', 'A4_LM', 'A5_LM', 'A6_LM', 'A7_LM', 'A8_LM', 'A9_LM', 'A10_LM','A11_LM', 'A12_LM', 'A13_LM', 'A14_LM', 'A15_LM', 'A16_LM', 'A17_LM','A18_LM']
for i in A:
    d[i] = pd.to_numeric(d[i], errors='coerce')
    d[i].isnull().sum()
    d[i].fillna(d[i].mean(),inplace=True)
#A1_LM
d['A1_LM'] = pd.to_numeric(d['A1_LM'], errors='coerce')
d['A1_LM'].isnull().sum()
d['A1_LM'].fillna(d['A1_LM'].mean(),inplace=True)

#A5_LM
d['A5_LM'] = pd.to_numeric(d['A5_LM'], errors='coerce')
d['A5_LM'].isnull().sum()
d['A5_LM'].fillna(d['A5_LM'].mean(),inplace=True)

#A7_LM
d['A7_LM'] = pd.to_numeric(d['A7_LM'], errors='coerce')
d['A7_LM'].isnull().sum()
d['A7_LM'].fillna(d['A7_LM'].mean(),inplace=True)

#A12_LM
d['A12_LM'] = pd.to_numeric(d['A12_LM'], errors='coerce')
d['A12_LM'].isnull().sum()
d['A12_LM'].fillna(d['A12_LM'].mean(),inplace=True)

#A14_LM
d['A14_LM'] = pd.to_numeric(d['A14_LM'], errors='coerce')
d['A14_LM'].isnull().sum()
d['A14_LM'].fillna(d['A14_LM'].mean(),inplace=True)

#A18_LM
d['A18_LM'] = pd.to_numeric(d['A18_LM'], errors='coerce')
d['A18_LM'].isnull().sum()
d['A18_LM'].fillna(d['A18_LM'].mean(),inplace=True)

#Ratings
d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']]=d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']].replace(np.nan,'N')

#Y/N
d["Y/N"].replace("y","Y",inplace=True)

#AGE
d['AGE'].replace("#NAME?",'',inplace=True)
d['AGE']=d['AGE'].apply(lambda x:str(x))
d['AGE']=d['AGE'].str.replace("-",'')
d['AGE']=pd.to_numeric(d['AGE'],errors='coerce')
d['AGE'].value_counts()
d=d.query("AGE>0 & AGE<=100")

#I_LM
d['I_LM']=d['I_LM'].str.replace(',','')
d['I_LM']=pd.to_numeric(d['I_LM'])
d['I_LM'].mean()
d['I_LM'].fillna(d['I_LM'].mean(),inplace=True)

#dummies
r=d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']]
r=pd.get_dummies(r)
d=d.join(r)

a=d['ASSET_LEVEL']
a=pd.get_dummies(a)
d=d.join(a)

d=d.drop(["ASSET_LEVEL",'RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4'],axis=1)

d.to_csv('CST_FINAL.csv', index=False)

#EDA
import scipy.stats
from scipy.stats import chi2
import pingouin as pp

continuous=['A_O_DT','EDUCATION_LEVEL', 'AGE', 'I_LM', 'F_S', 'A1_LM', 'A2_LM','A3_LM', 'A4_LM', 'A5_LM', 'A6_LM', 'A7_LM', 'A8_LM', 'A9_LM', 'A10_LM','A11_LM', 'A12_LM', 'A13_LM', 'A14_LM', 'A15_LM', 'A16_LM', 'A17_LM','A18_LM']
categoricals=['RATING_Q1_0', 'RATING_Q1_3', 'RATING_Q1_6','RATING_Q1_N', 'RATING_Q1_S', 'RATING_Q2_0', 'RATING_Q2_3','RATING_Q2_6', 'RATING_Q2_N', 'RATING_Q2_S', 'RATING_Q3_0','RATING_Q3_3', 'RATING_Q3_6', 'RATING_Q3_N', 'RATING_Q3_S','RATING_Q4_0', 'RATING_Q4_3', 'RATING_Q4_6', 'RATING_Q4_N','RATING_Q4_S', 'B', 'D', 'K', 'M', 'S', 'T', 'Y']
x=[]
for var in continuous:
     z=pp.welch_anova(d,dv=var,between=['Y/N'])   
     if(z['p-unc'].values[0]<=0.05):
         x.append(var)
      
for var in categoricals:
    ct_table=pd.crosstab(d[var],d["Y"])
    chi,p,dot,exp=scipy.stats.chi2_contingency(ct_table)
    if(p<=0.05):
        x.append(var)
    
X=d[['EDUCATION_LEVEL','B', 'D', 'K', 'M', 'S', 'T', 'Y', 'I_LM', 'F_S','RATING_Q1_0','RATING_Q1_3', 'RATING_Q1_6', 'RATING_Q1_N', 'RATING_Q1_S','RATING_Q2_0', 'RATING_Q2_3', 'RATING_Q2_6', 'RATING_Q2_N','RATING_Q2_S', 'RATING_Q3_0', 'RATING_Q3_3', 'RATING_Q3_6','RATING_Q3_N', 'RATING_Q3_S', 'RATING_Q4_0', 'RATING_Q4_3','RATING_Q4_6', 'RATING_Q4_N', 'RATING_Q4_S']]
y=d['Y/N']

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

#train/test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#model training 
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)


y_pred = classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
confusion = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

#Validation
print("Accuracy: {:.2f}%".format(accuracy * 100))
print("Confusion Matrix:\n",confusion)
print("Classification Report:\n",classification_rep)
#---------------------------------------------------------------------------------------------------------
import matplotlib.pyplot as plt
from matplotlib import style

style.use("ggplot")
plt.figure(figsize=(8,6))
plt.subplots_adjust(hspace=0.3,wspace=0.3)
plt.subplot(2,2,1)
plt.title('Title 1')
plt.plot([1,2,3,4,5,6,7,8,9,10],[2,4,6,8,10,12,14,16,18,20],color='r',linewidth='3')
plt.subplot(2,2,2)
plt.title('Title 2')
plt.plot([1,2,3,4,5,6,7,8,9,10],[2,7,6,3,6,14,17,16,8,15],color='b',linewidth='2')
plt.subplot(2,2,3)
plt.title('Title 3')
plt.plot([1,2,3,4,5,6,7,8,9,10],[1,4,8,8,0,7,19,16,8,20],color='g',linewidth='1')
plt.subplot(2,2,4)
plt.title('Title 4')
plt.plot([1,2,3,4,5,6,7,8,9,10],[2,7,6,3,6,14,17,16,8,15],color='b',linewidth='2')
plt.show()

style.use("ggplot")
#plt.hist([1,3,5,4,2,5,3,2,5,2,5,2,1,3,6,4,2,5,2,5,2,5,4,3,5,3],bins=5,color='g',label='N')
plt.pie([5,2,5,6,8],labels=['A','B','C','D','E'],explode=[0,0,0,0,0.5])
plt.title('Title')
plt.ylabel('Numbers')
plt.legend()
plt.show()
#----------------------------------------------------------------------------------------------------------
i=1
import seaborn as sns
for var in continuous:
    plt.figure(figsize=(6,6))
    plt.subplot(12,2,i)
    sns.violinplot(y=var, x='Y/N', data=d)
    plt.xlabel(var)
    plt.ylabel('Y/N')
    plt.title('Violin Plot of Continuous Variable by Category')
    plt.show()
    i=i+1

for var in categoricals:
    plt.figure(figsize=(6,6))
    plt.subplot(15,2,i)    
    df_cross = pd.crosstab(d[var], d['Y/N'])
    sns.heatmap(df_cross, annot=False, cmap='Blues')
    plt.xlabel(var)
    plt.ylabel('Y/N')
    plt.title('Heatmap of Category 1 and Category 2')
    plt.show()
    i=i+1


