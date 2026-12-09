import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv('basis_expansion.csv')
x = df['x'].values
y = df['y'].values

#EXPANSIÓN DE BASES (Basis Expansion)
#convertimos cada 'x' en un nuevo vector de características [x, cos(x)]
features_x = []
for val in x:
    # Cada punto pasa de 1 dimensión a 2 dimensiones: (x, cos(x))
    features_x.append([val, np.cos(val)])

X_transformado = np.array(features_x)

#ENTRENAR LA REGRESIÓN LINEAL EN EL NUEVO ESPACIO
modelo = LinearRegression()
modelo.fit(X_transformado, y)

print("Pendientes (coeficientes):", modelo.coef_)
print("Intersección:", modelo.intercept_)


indices_ordenados = np.argsort(x)
x_ordenado = x[indices_ordenados]
y_predicho = modelo.predict(X_transformado[indices_ordenados])

#GRAFICAS
plt.figure(figsize=(8, 6))
plt.scatter(x, y, color='#FF6BA2', s=15, alpha=0.6, label='Datos reales')
plt.plot(x_ordenado, y_predicho, color='#AC6EFF', linewidth=2, label='Ajuste lineal con expansión')
plt.title('Sinusoidal basis expansion')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(projection='3d')

ax.scatter(x, np.cos(x), y, color='#FF6BA2', s=20, label='Puntos en 3D')
x_mesh = np.linspace(x.min(), x.max(), 50)
xx_grid, yy_grid = np.meshgrid(x_mesh, np.cos(x_mesh))
zz_grid = modelo.coef_[0] * xx_grid + modelo.coef_[1] * yy_grid + modelo.intercept_

ax.plot_surface(xx_grid, yy_grid, zz_grid, color="#DEC5FF", alpha=0.4)

ax.set_title('Sinusoidal basis expansion in higher space')
ax.set_xlabel('x')
ax.set_ylabel('cos(x)')
ax.set_zlabel('y')
plt.show()