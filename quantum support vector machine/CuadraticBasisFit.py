import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.linear_model import LinearRegression

X, y = make_circles(n_samples=150, factor=0.4, noise=0.1, random_state=1)
X = 5 * X 
y_clases = y.copy()
y_clases[y_clases == 0] = -1

# Extraer todos las filas 
x1 = X[:, 0]
x2 = X[:, 1]

x1_grid, x2_grid = np.meshgrid(np.linspace(-6, 6, 200), np.linspace(-6, 6, 200))

# MAP (x1, x2) -> (x1, x2, x1^2, x2^2)  
features1 = []
for i in range(len(x1)):
    features1.append([x1[i], x2[i], x1[i]**2, x2[i]**2])
X_t1 = np.array(features1)

modelo1 = LinearRegression().fit(X_t1, y_clases)
w = modelo1.coef_
b = modelo1.intercept_

#w1*x1 + w2*x2 + w3*x1^2 + w4*x2^2 + b = 0
Z1 = w[0]*x1_grid + w[1]*x2_grid + w[2]*(x1_grid**2) + w[3]*(x2_grid**2) + b

plt.figure(figsize=(6, 5))
plt.scatter(x1[y_clases == 1], x2[y_clases == 1], color='#CC7AFF', s=20)
plt.scatter(x1[y_clases == -1], x2[y_clases == -1], color='#FF66B2', s=20)
plt.contour(x1_grid, x2_grid, Z1, levels=[0], colors='k', linestyles='--')
plt.title("Cuadratic Basis Fit - Original Coordinates\nMap: $(x_1, x_2) \\rightarrow (x_1, x_2, x_1^2, x_2^2)$", fontsize=10)
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()

# MAP (x1, x2) -> (x1^2, x1*x2, x2^2)
features2 = []
for i in range(len(x1)):
    features2.append([x1[i]**2, x1[i]*x2[i], x2[i]**2])
X_t2 = np.array(features2)

modelo2 = LinearRegression().fit(X_t2, y_clases)
w2 = modelo2.coef_
b2 = modelo2.intercept_

Z2 = w2[0]*(x1_grid**2) + w2[1]*(x1_grid*x2_grid) + w2[2]*(x2_grid**2) + b2

plt.figure(figsize=(6, 5))
plt.scatter(x1[y_clases == 1], x2[y_clases == 1], color='#CC7AFF', s=20)
plt.scatter(x1[y_clases == -1], x2[y_clases == -1], color='#FF66B2', s=20)
plt.contour(x1_grid, x2_grid, Z2, levels=[0], colors='k', linestyles='--')
plt.title("Cuadratic Basis Fit - Original Coordinates\nMap: $(x_1, x_2) \\rightarrow (x_1^2, x_1 \\cdot x_2, x_2^2)$", fontsize=10)
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()

fig = plt.figure(figsize=(6.5, 5.5))
ax = fig.add_subplot(projection='3d')
ax.scatter(X_t2[y_clases == 1, 0], X_t2[y_clases == 1, 1], X_t2[y_clases == 1, 2], color='#CC7AFF', s=20)
ax.scatter(X_t2[y_clases == -1, 0], X_t2[y_clases == -1, 1], X_t2[y_clases == -1, 2], color='#FF66B2', s=20)

#z3 = (-w1*z1 - w2*z2 - b) / w3
grid_z1, grid_z2 = np.meshgrid(np.linspace(0, 35, 20), np.linspace(-20, 20, 20))
grid_z3 = (-w2[0]*grid_z1 - w2[1]*grid_z2 - b2) / w2[2]

ax.plot_surface(grid_z1, grid_z2, grid_z3, color='cyan', alpha=0.3, edgecolor='none')
ax.set_title("Cuadratic Basis Fit - Transformed Coordinates\nMap: $(x_1, x_2) \\rightarrow (x_1^2, x_1 \\cdot x_2, x_2^2)$", fontsize=10)
ax.set_xlabel("$x_1^2$")
ax.set_ylabel("$x_1 \\cdot x_2$")
ax.set_zlabel("$x_2^2$")
plt.tight_layout()
plt.show()
