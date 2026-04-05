from sklearn.model_selection import train_test_split,RandomizedSearchCV,cross_validate
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score,recall_score,f1_score
from sklearn.svm import SVC 
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

import pandas as pd
import numpy as np

#A2
def hyperparameter(X,y,X_train,y_train,X_test,y_test):
    model=RandomForestClassifier()
    param_dist={'n_estimators':[50,100,200,300]} # number of individual models (trees) inside that estimator
    random_search=RandomizedSearchCV(estimator=model,param_distributions=param_dist,cv=5)  # estimator is model which can learn from data
    random_search.fit(X_train,y_train)
    print(f"Best parameters:{random_search.best_params_}")
    print(f"Best CV score:{random_search.best_score_}")
    best_model=random_search.best_estimator_
    train_score=best_model.score(X_train,y_train)
    test_Score=best_model.score(X_test,y_test)
    cv_results=cross_validate(best_model,X,y,cv=5,return_train_score=True)
    print(f"Mean train score:{np.mean(cv_results['train_score'])}")
    print(f"Mean validation score:{np.mean(cv_results['test_score'])}")

df=pd.read_excel("Lab02.xlsx",sheet_name="marketing_campaign")
df=df.dropna()
X=df.drop(columns=['ID','Education','Marital_Status','Dt_Customer','Response'])
y=df["Response"].values
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3)

#A3
models={
        "SVM":SVC(),
        "Decision Tree":DecisionTreeClassifier(),
        "Random Forest":RandomForestClassifier(),
        "AdaBoost":AdaBoostClassifier(),
        "Naive_Bayes":GaussianNB(),
        "MLP":MLPClassifier(max_iter=500),
        "XGBBoost":XGBClassifier(),
        "CatBoost":CatBoostClassifier(verbose=0)
    }
def evaluate(model,X_train,X_test,y_train,y_test):
    model.fit(X_train,y_train)
    y_train_pred=model.predict(X_train)
    y_test_pred=model.predict(X_test)
    results={
        "Train accuracy":accuracy_score(y_train,y_train_pred),
        "Test accuracy":accuracy_score(y_test,y_test_pred),
        "Train precision":precision_score(y_train,y_train_pred,average='weighted'),
        "Test precision":precision_score(y_test,y_test_pred,average='weighted'),
        "Train recall":recall_score(y_train,y_train_pred,average='weighted'),
        "Test recall":recall_score(y_test,y_test_pred,average='weighted'),
        "Train f1_score":f1_score(y_train,y_train_pred,average='weighted'),
        "Test f1_score":f1_score(y_test,y_test_pred,average='weighted')
    }
    return results
all_results={}
for name,model in models.items():
    all_results[name]=evaluate(model,X_train,X_test,y_train,y_test)
    
results_df=pd.DataFrame(all_results).T  # .T is transpose
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
print(results_df)
    
if __name__ == "__main__":
    df=pd.read_excel("Lab02.xlsx",sheet_name="marketing_campaign")
    df=df.dropna()
    X=df.drop(columns=['ID','Education','Marital_Status','Dt_Customer','Response'])
    y=df["Response"].values
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3)
    print(hyperparameter(X,y,X_train,y_train,X_test,y_test))