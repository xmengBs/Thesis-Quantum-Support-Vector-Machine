import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_csv('ml_data.csv')
feat0 = df['# feat_0'].values
feat1 = df['feat_1'].values
response = df['response'].values

# Crea la matriz de características (X)
n = len(df) # Cantidad total de filas
x = np.zeros((n, 3)) # Crea una matriz vacía de n filas y 3 columnas
for i in range(n):
    x[i, 0] = 1.0       # Agrega un 1 para calcular el sesgo (w0)
    x[i, 1] = feat0[i]  # Agrega la primera variable
    x[i, 2] = feat1[i]  # Agrega la segunda variable

y = response.reshape(-1, 1)


alphas_a_probar = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0] # Valores de regularización a evaluar
k = 4  # En cuántos grupos dividiremos los datos

indices = list(range(n)) # Crea una lista del 0 al n-1 para identificar las filas
tamaño_bloque = n // k   # Calcula cuántas filas tendrá cada grupo
promedios_de_error = []  # Lista vacía para guardar la calificación de cada alpha


for alpha in alphas_a_probar:
    errores_del_ciclo = [] # Guarda los 4 errores de los 4 "exámenes" de este alpha en particular
    
    for i in range(k):
        # Calcula los límites (inicio y fin) para separar el bloque de prueba actual
        inicio = i * tamaño_bloque
        fin = inicio + tamaño_bloque if i < k - 1 else n 
        
        # Separa los números de fila: unos para examinar y el resto para entrenar
        indices_prueba = indices[inicio:fin]
        indices_entrenamiento = indices[:inicio] + indices[fin:]
        
        # Extrae los datos reales de la matriz usando los números de fila calculados
        x_prueba = x[indices_prueba]
        y_prueba = y[indices_prueba]
        x_entrenamiento = x[indices_entrenamiento]
        y_entrenamiento = y[indices_entrenamiento]

        I = np.eye(3) # Matriz identidad (diagonal de unos) para sumar la penalización
        # Resuelve la fórmula: w = (X^T * X + alpha * I)^-1 * X^T * y
        w = np.linalg.inv((x_entrenamiento.T @ x_entrenamiento) + alpha * I) @ x_entrenamiento.T @ y_entrenamiento
    
        # Usa los pesos (w) calculados para adivinar las respuestas del bloque de prueba
        predicciones = x_prueba @ w
        # Mide qué tan equivocadas estuvieron las adivinanzas (Error Cuadrático Medio)
        error_cuadratico = np.mean((y_prueba - predicciones) ** 2)
        errores_del_ciclo.append(error_cuadratico) # Guarda el error de esta ronda
        
    # Calcula el error promedio de los 4 grupos y lo guarda
    error_promedio = sum(errores_del_ciclo) / k
    promedios_de_error.append(error_promedio)
    print(f"Probando alpha = {alpha:<6} | Error Promedio: {error_promedio:.4f}")


# Busca cuál fue el error más bajo en la lista y qué alpha lo consiguió
indice_ganador = promedios_de_error.index(min(promedios_de_error))
mejor_alpha = alphas_a_probar[indice_ganador]
print(f"\n-> El mejor alpha encontrado es: {mejor_alpha}")

# Entrenamiento definitivo usando el 100% de los datos y el mejor alpha encontrado
I_final = np.eye(3)
w_final = np.linalg.inv((x.T @ x) + mejor_alpha * I_final) @ x.T @ y
print(f"-> Pesos finales óptimos: {w_final.flatten()}\n")


fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Dibuja los puntos de los datos reales en el espacio 3D
ax.scatter(feat0, feat1, response, color='#FF66B2', s=50, label='Datos Reales')

# Crea una "malla" en el piso para poder graficar el plano encima
res = 15 # Define qué tan cuadriculada estará la malla
f0_min, f0_max = min(feat0), max(feat0)
f1_min, f1_max = min(feat1), max(feat1)
f0_grid, f1_grid = np.meshgrid(np.linspace(f0_min, f0_max, res), np.linspace(f1_min, f1_max, res))

# Calcula la altura del plano predictivo usando la ecuación: y = w0 + w1*x1 + w2*x2
response_grid = w_final[0] + w_final[1] * f0_grid + w_final[2] * f1_grid

# Dibuja el plano predictivo flotando entre los puntos
ax.plot_surface(f0_grid, f1_grid, response_grid, color='#DBB4EB', alpha=0.6, edgecolor='white', linewidth=0.5)

# Etiquetas e información del gráfico
ax.set_xlabel('feat_0')
ax.set_ylabel('feat_1')
ax.set_zlabel('response')
ax.set_title(f'Ridge Regression Optimizado (Alpha = {mejor_alpha})')
plt.legend()
plt.show()