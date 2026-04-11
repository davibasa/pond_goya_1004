# Bovine Pose Estimation - Análise Biomecânica e Geométrica

Implementação alternativa de pose estimation para bovinos utilizando o [Animal Pose Dataset](https://sites.google.com/view/animal-pose/), com foco em **análise biomecânica** (ângulos articulares, proporções corporais) e **classificação geométrica de estados de pose**.

**Autor:** Davi Basa  
**Repositório:** Projeto acadêmico - Inteli  
**Branch:** `strategy/biomechanical`

## Sumário

1. [Análise Exploratória de Dados](#1-análise-exploratória-de-dados)
2. [Pipeline de Extração de Características Biomecânicas](#2-pipeline-de-extração-de-características-biomecânicas)
3. [Resultados Finais](#3-resultados-finais)
4. [Conclusões](#4-conclusões)

## Setup

### Requisitos

```bash
pip install -r requirements.txt
```

### Dataset

O dataset é baixado automaticamente via [Kaggle](https://www.kaggle.com/datasets/bloodaxe/animal-pose-dataset) no notebook. Alternativamente, baixe manualmente e extraia em `data/animalpose/`.

### Executar

```bash
jupyter notebook bovine_pose_estimation.ipynb
```

---

## 1. Análise Exploratória de Dados

### 1.1 Regiões Anatômicas

![Regiões Anatômicas](figures/anatomical_regions.png)

Os 20 keypoints são agrupados em 4 regiões anatômicas funcionais:
- **Cabeça** (5 kps): olhos, nariz, orelhas
- **Coluna** (3 kps): garganta, cernelha, base da cauda
- **Membros Dianteiros** (6 kps): cotovelos, joelhos, patas dianteiras
- **Membros Traseiros** (6 kps): cotovelos, joelhos, patas traseiras

### 1.2 Visibilidade por Região Anatômica

![Visibilidade por Região](figures/region_visibility.png)

A análise por região mostra que a cabeça é a região mais visível em todas as espécies, enquanto os membros traseiros são os mais frequentemente oclusos, especialmente em bovinos.

### 1.3 Proporções Corporais entre Espécies

![Proporções Corporais](figures/body_proportions_cross_species.png)

Cavalos e bovinos apresentam razões perna/tronco similares, distintas de gatos e cachorros, refletindo diferenças anatômicas reais entre quadrúpedes de grande e pequeno porte.

### 1.4 Simetria Bilateral

![Simetria](figures/symmetry_distribution.png)

A maioria dos bovinos apresenta assimetria moderada, consistente com fotografias laterais onde um lado do corpo fica parcialmente oculto. A análise por par de keypoints revela quais articulações são mais assimétricas.

---

## 2. Pipeline de Extração de Características Biomecânicas

### 2.1 Visão Geral do Pipeline

![Pipeline](figures/pipeline_overview.png)

O pipeline biomecânico extrai 4 tipos de características:

1. **Ângulos Articulares (9):** Pescoço, ombros (esq/dir), quadris (esq/dir), joelhos (4)
2. **Distâncias Segmentares (8):** Tronco, pescoço, largura da cabeça, 4 comprimentos de perna
3. **Proporções Corporais (4):** Dianteiros/traseiros, perna/tronco, pescoço/tronco, cabeça/corpo
4. **Estado de Pose (4 classes):** Classificação baseada em regras geométricas

### 2.2 Cálculo de Ângulos Articulares

![Exemplo de Ângulos](figures/angle_computation_example.png)

Cada ângulo é calculado entre 3 keypoints consecutivos usando o produto vetorial:

| Ângulo | Keypoints (A - Vértice - B) |
|--------|------------------------------|
| Pescoço | Nariz - Garganta - Cernelha |
| Ombro Esq. | Garganta - Cotovelo - Joelho |
| Quadril Esq. | Cauda - Cotovelo Tras. - Joelho Tras. |
| Joelho Diant. | Cotovelo - Joelho - Pata |
| Joelho Tras. | Cotovelo Tras. - Joelho Tras. - Pata Tras. |

### 2.3 Classificação de Estado de Pose

A classificação é baseada em regras geométricas:

| Estado | Regra |
|--------|-------|
| **Pastando** | Nariz abaixo da cernelha + ângulo pescoço < 120 graus |
| **Caminhando** | Diferença > 20 graus entre ângulos dos joelhos |
| **Virando** | Cernelha deslocada da linha garganta-cauda |
| **Em Pé** | Padrão (joelhos > 150 graus) |

---

## 3. Resultados Finais

### 3.1 Distribuição dos Ângulos Articulares

![Ângulos](figures/joint_angle_distributions.png)

As distribuições dos 9 ângulos articulares revelam faixas típicas para bovinos. Os joelhos tipicamente variam entre 120 e 170 graus, enquanto o pescoço varia entre 90 e 160 graus dependendo da atividade.

### 3.2 Classificação por Estado de Pose

![Classificação](figures/pose_state_classification.png)

Exemplos visuais de cada estado de pose classificado, com esqueleto e ângulos articulares anotados.

### 3.3 Distribuição dos Estados de Pose

![Distribuição de Estados](figures/pose_state_distribution.png)

A maioria dos bovinos do dataset foi classificada como "Em Pé", refletindo o viés de imagens estáticas onde poses neutras são mais comuns.

### 3.4 Heatmap de Simetria

![Simetria Heatmap](figures/symmetry_heatmap.png)

A assimetria por par de keypoints mostra quais articulações são mais afetadas pela orientação lateral do animal.

### 3.5 Proporções por Estado de Pose

![Radar Charts](figures/proportion_radar_charts.png)

Os radar charts comparam as proporções corporais médias entre os 4 estados de pose, revelando diferenças sutis na geometria corporal associadas a cada atividade.

### 3.6 Correlação entre Ângulos

![Correlação](figures/angle_correlation_matrix.png)

A matriz de correlação entre ângulos articulares e visibilidade mostra relações entre as medidas biomecânicas.

### 3.7 Tabela de Medidas Anatômicas

![Medidas](figures/measurement_summary_table.png)

Tabela completa com média, desvio padrão, mínimo e máximo de todos os ângulos e distâncias calculados.

### 3.8 Exemplos Anotados

| Em Pé | Pastando | Caminhando |
|-------|----------|------------|
| ![Standing](figures/annotated_example_standing.png) | ![Grazing](figures/annotated_example_grazing.png) | ![Walking](figures/annotated_example_walking.png) |

### 3.9 Galeria de Bovinos

![Galeria](figures/cow_gallery.png)

### 3.10 Estatísticas Resumo

![Estatísticas](figures/summary_statistics.png)

### 3.11 Galeria de Resultados

![Resultados](figures/results_gallery.png)

---

## 4. Conclusões

### 4.1 Principais Aprendizados

- **Ângulos articulares discriminam estados de pose:** O ângulo do pescoço é o melhor indicador para diferenciar pastejo de postura ereta.
- **Faixas típicas identificadas:** Joelhos entre 120-170 graus (em pé), pescoço 90-160 graus (variável).
- **Simetria bilateral revela orientação:** Alta simetria indica vista frontal/traseira.
- **Proporções são estáveis:** Razões corporais variam pouco entre indivíduos, são características de espécie.
- **Classificação baseada em regras é viável:** 4 estados identificáveis com regras simples.

### 4.2 Aplicações para Pecuária de Precisão

- **Detecção de claudicação:** Assimetria persistente nos membros.
- **Monitoramento comportamental:** Tempo pastando vs descansando vs caminhando.
- **Bem-estar animal:** Poses atípicas como indicador de desconforto.

### 4.3 Limitações

- Ângulos 2D diferem dos ângulos 3D reais.
- Limiares de classificação definidos empiricamente.
- Keypoints invisíveis limitam cálculos.
- Dataset estático (sem informação temporal).

### 4.4 Trabalhos Futuros

- Reconstrução 3D com múltiplas câmeras.
- Classificador treinado (random forest / rede neural).
- Análise temporal em vídeo.
- Keypoints específicos para bovinos (chifres, úbere).
- Validação com especialistas veterinários.

---

## Referências

- Cao, J., Tang, H., Fang, H.S., Shen, X., Lu, C., & Tai, Y.W. (2019). Cross-Domain Adaptation for Animal Pose Estimation. *ICCV 2019*.
- [Animal Pose Dataset - Site Oficial](https://sites.google.com/view/animal-pose/)
- [Animal Pose Dataset - Kaggle](https://www.kaggle.com/datasets/bloodaxe/animal-pose-dataset)
- Flower, F.C., & Weary, D.M. (2006). Effect of hoof pathologies on subjective assessments of dairy cow gait. *Journal of Dairy Science*.
- Russello, H., van der Tol, P.P.J., & Muñoz, A.R. (2022). T-LEAP: Occlusion-robust pose estimation of walking cows. *Computers and Electronics in Agriculture*.
