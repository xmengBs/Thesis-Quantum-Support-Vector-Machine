import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# datos
df = pd.read_csv('ml_data.csv')
feat0 = df['# feat_0'].values
feat1 = df['feat_1'].values
response = df['response'].values

# matriz 
n = len(df)
x = np.zeros((n, 3))
for i in range(n):
    x[i, 0]=1.0        # Columna de unos(1) (para el sesgo w0)
    x[i, 1]= feat0[i]
    x[i, 2] = feat1[i]

y = response.reshape(-1, 1)

alpha = 0.1  # Fuerza de regularización 
I = np.eye(x.shape[1])

# Fórmula de Ridge: (X^T * X + alpha * I)^-1 * X^T * y
w = np.linalg.inv((x.T@x)+alpha*I)@x.T@y

print(f"Pesos calculados (w):, w")

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(feat0, feat1, response, color='#FF66B2', s=50, label='Datos Reales')

res = 15 #define cuantos cuadros va a tener la red de plano 
f0_min, f0_max = min(feat0), max(feat0)
f1_min, f1_max = min(feat1), max(feat1)
f0_grid, f1_grid = np.meshgrid(np.linspace(f0_min, f0_max, res), np.linspace(f1_min, f1_max, res))

# ecuacion de la de la recta y= w_0 + w_1x_1 + w_2x_2) 
response_grid = w[0] + w[1] * f0_grid + w[2] * f1_grid

ax.plot_surface(f0_grid, f1_grid, response_grid, color='#DBB4EB', alpha=0.6, edgecolor='white', linewidth=0.5)

ax.set_xlabel('feat_0')
ax.set_ylabel('feat_1')
ax.set_zlabel('response')
ax.set_title('Modelo de regresion lineal')
plt.legend()
plt.show() 