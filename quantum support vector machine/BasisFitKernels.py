import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.linear_model import RidgeClassifierCV
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split

# GENERACION DE DATOS 
X, y = make_circles(n_samples=150, factor=0.4, noise=0.1, random_state=1)
X = 5 * X 
y_clases = np.where(y == 0, -1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_clases, test_size=0.25, random_state=42, stratify=y_clases
)

x1_grid, x2_grid = np.meshgrid(np.linspace(-6, 6, 200), np.linspace(-6, 6, 200))
grid_2d = np.c_[x1_grid.ravel(), x2_grid.ravel()]

# RIDGE CLASSIFIER
X_train_poly = np.column_stack([X_train[:, 0]**2, X_train[:, 0]*X_train[:, 1], X_train[:, 1]**2])
X_test_poly = np.column_stack([X_test[:, 0]**2, X_test[:, 0]*X_test[:, 1], X_test[:, 1]**2])
grid_poly_explicit = np.column_stack([x1_grid.ravel()**2, x1_grid.ravel()*x2_grid.ravel(), x2_grid.ravel()**2])

ridge_model = RidgeClassifierCV(alphas=[0.1, 1.0, 10.0, 100.0, 1000.0], cv=5).fit(X_train_poly, y_train)
acc_ridge = ridge_model.score(X_test_poly, y_test)
Z_ridge = ridge_model.decision_function(grid_poly_explicit).reshape(x1_grid.shape)

# SVM POLINOMIAL
param_grid_poly = {'C': [0.1, 1, 10, 100], 'coef0': [0, 1, 2]}
svm_poly_cv = GridSearchCV(SVC(kernel='poly', degree=2), param_grid_poly, cv=5, scoring='accuracy').fit(X_train, y_train)
best_svm_poly = svm_poly_cv.best_estimator_
acc_poly = best_svm_poly.score(X_test, y_test)
Z_poly = best_svm_poly.decision_function(grid_2d).reshape(x1_grid.shape)

# SVM GAUSSIANO (RBF) 
param_grid_rbf = {'C': [0.1, 1, 10, 100], 'gamma': [0.01, 0.1, 1, 10]}
svm_rbf_cv = GridSearchCV(SVC(kernel='rbf'), param_grid_rbf, cv=5, scoring='accuracy').fit(X_train, y_train)
best_svm_rbf = svm_rbf_cv.best_estimator_
acc_rbf = best_svm_rbf.score(X_test, y_test)
Z_rbf = best_svm_rbf.decision_function(grid_2d).reshape(x1_grid.shape)

# VISUALIZACION
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

plots_data = [
    (axes[0], Z_ridge, rf"Ridge Classifier (Acc: {acc_ridge:.2%})" + "\n" + rf"$\lambda = {ridge_model.alpha_:.2f}$"),
    (axes[1], Z_poly, rf"SVM Polinomial (Acc: {acc_poly:.2%})" + "\n" + rf"$C = {best_svm_poly.C}$, $coef0 = {best_svm_poly.coef0}$"),
    (axes[2], Z_rbf, rf"SVM Gaussiano (Acc: {acc_rbf:.2%})" + "\n" + rf"$C = {best_svm_rbf.C}$, $\gamma = {best_svm_rbf.gamma}$")
]

for ax, Z, title in plots_data:
    ax.scatter(X[y_clases == 1, 0], X[y_clases == 1, 1], color='#CC7AFF', s=20)
    ax.scatter(X[y_clases == -1, 0], X[y_clases == -1, 1], color='#FF66B2', s=20)
    ax.contour(x1_grid, x2_grid, Z, levels=[0], colors='k', linestyles='--')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()