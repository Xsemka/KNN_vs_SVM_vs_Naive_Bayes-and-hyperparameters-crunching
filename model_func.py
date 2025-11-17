import numpy as np
import pandas as pd
import matplotlib as plt
import sklearn  
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score
import datetime
import concurrent.futures

class TimeOutException(Exception):
    pass


def fit_and_predict(model, x_train, y_train, x_test):
    model.fit(x_train, y_train)
    return model.predict(x_test)

def train(models, x_train, y_train, x_test, y_test):
    result = {}
    best_f1 = 0
    best_model_name = None
    i = 0

    for model in models.keys():
        i += 1
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(fit_and_predict, models[model], x_train, y_train, x_test)
            try:
                y_pred = future.result(timeout=600)
            except concurrent.futures.TimeoutError:
                print(datetime.datetime.now().time(),"||", i,"/", len(models.keys()), model, "timeout error")
                continue



        acc = accuracy_score(y_pred, y_test)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        error = 1 - acc
        print(datetime.datetime.now().time(),"||", i,"/", len(models.keys()), model,[acc, prec, rec, f1, error])
        result.update({model:[model, acc, prec, rec, f1, error]})

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = model
            
    return models, result, best_model_name, best_f1

