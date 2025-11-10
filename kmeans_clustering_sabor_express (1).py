import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 1. Geração de Dados Sintéticos de Entregas
#    Simulando 50 pedidos de entrega na região central da cidade.
#    As coordenadas são fictícias, representando Latitude e Longitude.
# ==============================================================================

# Definindo uma semente para reprodutibilidade
np.random.seed(42)

# Gerando dados de Latitude e Longitude para 50 entregas
# Assumindo que a região central está em torno de (-23.5, -46.6)
latitude = -23.5 + np.random.randn(50) * 0.05
longitude = -46.6 + np.random.randn(50) * 0.08

data = pd.DataFrame({
    'Latitude': latitude,
    'Longitude': longitude
})

# Ponto de partida/restaurante (fictício)
restaurante = pd.DataFrame({
    'Latitude': [-23.5],
    'Longitude': [-46.6]
})

# ==============================================================================
# 2. Pré-processamento dos Dados
#    Escalonamento dos dados é importante para o K-Means, pois ele usa distâncias.
# ==============================================================================
X = data[['Latitude', 'Longitude']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================================================================
# 3. Aplicação do Algoritmo K-Means
#    Vamos assumir que a "Sabor Express" tem 4 entregadores (K=4) disponíveis
#    durante o horário de pico.
# ==============================================================================
K = 4
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
data['Cluster'] = kmeans.fit_predict(X_scaled)

# Obtendo os centroides (representam o centro de cada zona de entrega)
centroids_scaled = kmeans.cluster_centers_

# Invertendo o escalonamento dos centroides para obter as coordenadas reais
centroids = scaler.inverse_transform(centroids_scaled)

# ==============================================================================
# 4. Visualização dos Resultados
# ==============================================================================

plt.figure(figsize=(10, 8))

# Cores para os clusters
colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']

# Plotando os pontos de entrega, coloridos por cluster
for i in range(K):
    cluster_data = data[data['Cluster'] == i]
    plt.scatter(cluster_data['Longitude'], cluster_data['Latitude'],
                s=50, c=colors[i % len(colors)], label=f'Cluster {i+1} ({len(cluster_data)} entregas)', alpha=0.7)

# Plotando os centroides
plt.scatter(centroids[:, 1], centroids[:, 0],
            s=200, marker='X', c='black', label='Centroides (Centro da Zona)', edgecolors='white')

# Plotando o restaurante
plt.scatter(restaurante['Longitude'], restaurante['Latitude'],
            s=300, marker='*', c='gold', label='Restaurante (Ponto de Partida)', edgecolors='black')

plt.title(f'Agrupamento de Entregas da "Sabor Express" com K-Means (K={K})')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.gca().set_aspect('equal', adjustable='box')
plt.savefig('kmeans_clustering_sabor_express.png')

# ==============================================================================
# 5. Saída do Resultado
# ==============================================================================
print(f"Total de Entregas: {len(data)}")
print(f"Número de Entregadores (K): {K}\n")
print("Distribuição de Entregas por Entregador (Cluster):")
print(data['Cluster'].value_counts().sort_index())
print("\nCoordenadas dos Centroides (Centros das Zonas de Entrega):")
for i, (lat, lon) in enumerate(centroids):
    print(f"Cluster {i+1}: Latitude={lat:.4f}, Longitude={lon:.4f}")

# O próximo passo seria aplicar um algoritmo de otimização de rota (TSP)
# em cada um dos 4 clusters, partindo do restaurante.
