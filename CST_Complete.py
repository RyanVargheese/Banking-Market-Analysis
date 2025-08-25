import os
import numpy as np


os.getcwd()
os.chdir("C:\\Users\\91931\\OneDrive\\Desktop\\Python 5")

import pandas as pd
d=pd.read_csv("CST.csv")
d.columns
d["ASSET_LEVEL"].fillna("T",inplace=True)
d["ASSET_LEVEL"]=d["ASSET_LEVEL"].replace("?","T")

d["Y/N"].replace("y","Y",inplace=True)

d['A12_LM'] = pd.to_numeric(d['A12_LM'], errors='coerce')
d['A5_LM'].isnull().sum()
d['A5_LM'].value_counts()
d['A5_LM'].mean()
d['A5_LM'].fillna(134950.7,inplace=True)

d=d.drop(['Unnamed: 0','Unnamed: 1','Unnamed: 10'],axis=1)
d=d.drop('F_IN',axis=1)

d['I_LM']=d['I_LM'].str.replace(',','')
d['I_LM']=pd.to_numeric(d['I_LM'])
d.loc[14,'I_LM']
d['I_LM'].mean()
d['I_LM'].fillna(552850,inplace=True)


d['AGE'].replace("#NAME?",'',inplace=True)
d['AGE']=d['AGE'].apply(lambda x:str(x))
d['AGE']=d['AGE'].str.replace("-",'')
d['AGE']=pd.to_numeric(d['AGE'],errors='coerce')
d['AGE'].value_counts()
d=d.query("AGE>0 & AGE<=100")

d['EDUCATION_LEVEL'].median()
d['EDUCATION_LEVEL'].fillna(58,inplace=True)

d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']]=d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']].replace(3.5,np.nan)
d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']]=d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']].replace(5,'S')
d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']]=d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']].replace(np.nan,'N')
r=d[['RATING_Q1','RATING_Q2','RATING_Q3','RATING_Q4']]
r=pd.get_dummies(r)
a=d['ASSET_LEVEL']
a=pd.get_dummies(a)
d=d.join(r)
d=d.drop(["ASSET_LEVEL"],axis=1)
d=d.drop(['A1_LM', 'A2_LM', 'A3_LM', 'A4_LM', 'A5_LM', 'A6_LM', 'A7_LM', 'A8_LM','A9_LM', 'A10_LM', 'A11_LM', 'A12_LM', 'A13_LM', 'A14_LM', 'A15_LM','A16_LM', 'A17_LM', 'A18_LM'],axis=1)
d.to_csv('CST.csv', index=False)
import scipy.stats
from scipy.stats import chi2
import pingouin as pp
ct_table=pd.crosstab(d["Y/N"],d["Y"])
chi,p,dot,exp=scipy.stats.chi2_contingency(ct_table)

pp.welch_anova(d,dv='A12_LM',between=['Y/N'])

data=d.drop('Y/N',axis=1)

X=d[['EDUCATION_LEVEL','B', 'D', 'K', 'M', 'S', 'T', 'Y', 'I_LM', 'F_S','RATING_Q1_0.0','RATING_Q1_3.0', 'RATING_Q1_6.0', 'RATING_Q1_N', 'RATING_Q1_S','RATING_Q2_0.0', 'RATING_Q2_3.0', 'RATING_Q2_6.0', 'RATING_Q2_N','RATING_Q2_S', 'RATING_Q3_0.0', 'RATING_Q3_3.0', 'RATING_Q3_6.0','RATING_Q3_N', 'RATING_Q3_S', 'RATING_Q4_0.0', 'RATING_Q4_3.0','RATING_Q4_6.0', 'RATING_Q4_N', 'RATING_Q4_S']]
y=d['Y/N']
#---------------------------------------------------------------------------------
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)


y_pred = classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
confusion = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print("Accuracy: {:.2f}%".format(accuracy * 100))
print("Confusion Matrix:")
print(confusion)
print("Classification Report:")
print(classification_rep)
