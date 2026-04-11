# Bovine Pose Estimation - Análise Estatística e Interativa

Implementação alternativa de pose estimation para bovinos utilizando o [Animal Pose Dataset](https://sites.google.com/view/animal-pose/), com foco em **métodos estatísticos rigorosos** (testes de hipótese, PCA, clustering avançado) e **visualizações interativas** (Plotly).

**Autor:** Davi Basa  
**Repositório:** Projeto acadêmico - Inteli  
**Branch:** `strategy/statistical-interactive`

## Sumário

1. [Análise Exploratória de Dados](#1-análise-exploratória-de-dados)
2. [Pipeline de Processamento Estatístico](#2-pipeline-de-processamento-estatístico)
3. [Resultados Finais](#3-resultados-finais)
4. [Conclusões](#4-conclusões)

## Setup

### Requisitos

```bash
pip install -r requirements.txt
```

Dependências extras desta branch: `plotly`, `umap-learn`, `kaleido`

### Dataset

O dataset é baixado automaticamente via [Kaggle](https://www.kaggle.com/datasets/bloodaxe/animal-pose-dataset) no notebook. Alternativamente, baixe manualmente e extraia em `data/animalpose/`.

### Executar

```bash
jupyter notebook bovine_pose_estimation.ipynb
```

---

## 1. Análise Exploratória de Dados

### 1.1 Distribuição de Anotações por Categoria (Interativo)

![Distribuição por Categoria](figures/category_distribution_interactive.png)

O gráfico interativo Plotly permite explorar a distribuição de anotações por categoria com hover mostrando contagem de imagens e percentual. Cachorros dominam com 28,9%, enquanto bovinos representam 13,8% do dataset (842 anotações).

### 1.2 Testes Estatísticos Cross-Species

![Testes Estatísticos](figures/statistical_tests_table.png)

Aplicamos testes estatísticos formais para validar diferenças entre categorias:

- **Kruskal-Wallis:** Confirmou diferença significativa na distribuição de keypoints visíveis entre as 5 categorias (p < 0.001).
- **Chi² por keypoint:** Quase todos os keypoints apresentam visibilidade significativamente diferente entre espécies, com os maiores efeitos nos membros traseiros (Cramér's V > 0.15).

### 1.3 Heatmap Interativo de Visibilidade

![Heatmap Interativo](figures/visibility_heatmap_interactive.png)

O heatmap Plotly interativo permite explorar a visibilidade de cada keypoint por categoria com valores exatos no hover. Bovinos apresentam as menores taxas de visibilidade nos cotovelos traseiros (~41%).

### 1.4 Violin Plots

![Violin Plots](figures/violin_keypoint_distribution.png)

Os violin plots revelam que bovinos e cavalos têm distribuições mais largas (maior variância) de keypoints visíveis que gatos e cachorros, sugerindo maior diversidade de poses ou mais oclusão.

---

## 2. Pipeline de Processamento Estatístico

### 2.1 Visão Geral do Pipeline

![Pipeline](figures/pipeline_overview.png)

O pipeline estatístico consiste em 5 etapas:

1. **Keypoints Brutos:** Extração dos 20 keypoints por instância
2. **Imputação:** Keypoints invisíveis substituídos pela posição média do keypoint
3. **Normalização:** Coordenadas normalizadas pela bounding box (0-1)
4. **Alinhamento Procrustes:** Translação, rotação e escala para pose canônica
5. **PCA/UMAP:** Redução de dimensionalidade e embedding

### 2.2 Análise de Componentes Principais (PCA)

![PCA Variância](figures/pca_variance_explained.png)

A PCA revelou que ~7-10 componentes principais capturam 90% da variância nas poses bovinas, indicando dimensionalidade intrínseca baixa no espaço de poses.

### 2.3 Alinhamento de Procrustes

![Procrustes](figures/procrustes_alignment_example.png)

O alinhamento de Procrustes remove variação de orientação e escala entre as poses, permitindo comparação direta. Acima, 4 exemplos de poses antes e depois do alinhamento.

---

## 3. Resultados Finais

### 3.1 Espaço PCA 3D

![PCA 3D](figures/pca_3d_scatter.png)

Visualização interativa 3D dos 3 primeiros componentes PCA, colorida por cluster DBSCAN. A estrutura tridimensional revela agrupamentos naturais de poses.

### 3.2 Clusters DBSCAN

![DBSCAN](figures/dbscan_clusters.png)

O DBSCAN identifica clusters de densidade e marca outliers automaticamente. O gráfico de distância KNN mostra a seleção do parâmetro epsilon.

### 3.3 Dendrograma Hierárquico

![Dendrograma](figures/hierarchical_dendrogram.png)

O dendrograma (método Ward) oferece uma visão hierárquica da similaridade entre poses, com corte em k=4 clusters.

### 3.4 Comparação de Métodos de Clustering

![Silhouette](figures/silhouette_comparison.png)

Comparação dos silhouette scores entre KMeans, DBSCAN e clustering hierárquico. Cada método tem vantagens distintas.

### 3.5 Poses Outliers

![Outliers](figures/outlier_poses.png)

As poses identificadas como outliers pelo DBSCAN representam instâncias atípicas — frequentemente bovinos com poucos keypoints visíveis ou poses incomuns.

### 3.6 Embedding UMAP

![UMAP](figures/umap_2d_scatter.png)

O UMAP projeta as poses em 2D preservando estrutura local. Os clusters KMeans são visíveis como regiões distintas, correspondendo a diferentes orientações do animal.

### 3.7 Matriz de Correlação

![Correlação](figures/feature_correlation_matrix.png)

A correlação entre componentes PCA, número de keypoints visíveis e área da bounding box revela relações entre a pose e as propriedades da imagem.

### 3.8 Poses Médias por Cluster

![Cluster Means](figures/cluster_pose_means.png)

A pose média de cada cluster KMeans mostra o esqueleto representativo, revelando as orientações predominantes: lateral esquerda, lateral direita, frontal/parcial e compacta.

### 3.9 PCA Cross-Species

![Cross-Species](figures/cross_species_pca.png)

A projeção PCA de todas as 5 espécies mostra sobreposição parcial entre bovinos e cavalos (anatomia similar), com gatos e cachorros formando distribuições distintas.

### 3.10 Estatísticas Resumo

![Estatísticas](figures/summary_statistics.png)

### 3.11 Galeria de Resultados

![Resultados](figures/results_gallery.png)

---

## 4. Conclusões

### 4.1 Principais Aprendizados

- **Testes estatísticos validam diferenças:** Kruskal-Wallis e Chi² confirmam que diferenças entre espécies são significativas.
- **PCA revela dimensionalidade baixa:** 7-10 componentes capturam 90% da variância, simplificando a análise.
- **DBSCAN detecta outliers:** Poses atípicas que métodos particionais ignoram.
- **Procrustes é essencial:** Remove variação espúria de orientação e escala.
- **Visualizações interativas facilitam exploração:** Plotly permite investigar pontos individuais.

### 4.2 Limitações

- Imputação por média pode introduzir viés para poses atípicas.
- Procrustes assume correspondência perfeita entre keypoints.
- UMAP é sensível a hiperparâmetros.
- Dataset pequeno (842 amostras) para métodos baseados em densidade.

### 4.3 Trabalhos Futuros

- t-SNE como alternativa ao UMAP.
- HDBSCAN para clustering hierárquico baseado em densidade.
- Análise temporal para sequências de vídeo.
- Integração com modelos de deep learning.

---

## Referências

- Cao, J., Tang, H., Fang, H.S., Shen, X., Lu, C., & Tai, Y.W. (2019). Cross-Domain Adaptation for Animal Pose Estimation. *ICCV 2019*.
- [Animal Pose Dataset - Site Oficial](https://sites.google.com/view/animal-pose/)
- [Animal Pose Dataset - Kaggle](https://www.kaggle.com/datasets/bloodaxe/animal-pose-dataset)
- McInnes, L., Healy, J., & Astels, S. (2017). HDBSCAN: Hierarchical density based clustering. *JOSS*.
- McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection. *arXiv:1802.03426*.
- Gower, J.C. (1975). Generalized Procrustes Analysis. *Psychometrika*.
