import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Carregar dados do Excel
file_path = 'Basedados_B2.xlsx'
df = pd.read_excel(file_path)

# Supondo que a última coluna seja a saída desejada
y = df.iloc[:, -1].values
X = df.iloc[:, :-1].values

# Adicionar bias
X_bias = np.c_[np.ones(X.shape[0]), X]

# Parâmetros do Adaline
eta = 0.01  # taxa de aprendizado
n_iter = 100
w = np.zeros(X_bias.shape[1])

# Treinamento Adaline
for _ in range(n_iter):
    output = X_bias.dot(w)
    errors = y - output
    w += eta * X_bias.T.dot(errors) / X.shape[0]

print('Pesos finais:', w)

# Predição
y_pred = X_bias.dot(w)

# Visualização
plt.scatter(X[:, 0], y, color='blue', label='Dados reais')
plt.plot(X[:, 0], y_pred, color='red', label='Adaline')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.title('Adaline - Regressão Linear')
plt.show()
