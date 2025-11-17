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
from model_func import train
import visualFunc

dataPath = "Student_performance_data _.csv"
dataSet = pd.read_csv(dataPath)
dataSet["GradeClass"] = dataSet["GradeClass"].astype(int)

visualFunc.corr_values([dataSet["GradeClass"].to_list(), dataSet["GPA"].to_list()], ["GradeClass", "GPA"], "corr GradeClass - GPA")
dataSet.drop("StudentID", axis=1, inplace=True)



data = dataSet.copy()
y = data["GradeClass"]
data.drop("GradeClass", axis=1, inplace=True)
x = data


scaler = StandardScaler()
X_scaled = scaler.fit_transform(x)


x_train, x_test, y_train, y_test = train_test_split(X_scaled, y, train_size=0.7, random_state=42)

models = {"Naive_Bayes":GaussianNB()}

K = tuple(i for i in range(5, 30) if i%5 != 0)
P = tuple(range(2, 50))
for k in K:
    for p in P:
        models.update({("knn", k,p):KNeighborsClassifier(n_neighbors=k, metric="minkowski",p=p)})

C = range(-5, 5)
DEGREE = range(3, 10)
for c in C:
    for degree in DEGREE:
        models.update({("rbf",10**c, degree): SVC(C=10**c, kernel="rbf", degree=degree, coef0=0.0)})
for c in C:
    for degree in DEGREE:
        models.update({("poly",10**c, degree): SVC(C=10**c, kernel="poly", degree=degree, coef0=0.0)})

models, result, best_f1_model, best_f1 = train(models, x_train, y_train, x_test, y_test)

metrics_df = pd.DataFrame(list(result.values()), columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'Error'])
print("Метрики классификации:")
print(metrics_df)

plt.figure(figsize=(6,4))
colors = ['skyblue' if model != best_f1_model else 'red' for model in metrics_df['Model']]
plt.bar(metrics_df['Model'], metrics_df['Error'], color=colors)
plt.ylabel('Error (1 - Accuracy)')
plt.title('Сравнение ошибок моделей (красным выделена лучшая по F1-score)')
plt.show()

print(f"Лучшая модель по F1-score класса 1: {best_f1_model} (F1 = {best_f1:.4f})")




