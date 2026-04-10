# Bovine Pose Estimation - Animal Pose Dataset

Implementação de pose estimation para bovinos utilizando o [Animal Pose Dataset](https://sites.google.com/view/animal-pose/), um dataset de referência para estimação de pose animal com anotações de 20 keypoints anatômicos.

**Autor:** Davi Basa  
**Repositório:** Projeto acadêmico - Inteli

## Sumário

1. [Análise Exploratória de Dados](#1-análise-exploratória-de-dados)
2. [Filtragem de Bovinos e Pipeline de Processamento](#2-filtragem-de-bovinos-e-pipeline-de-processamento)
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

O Animal Pose Dataset contém **6.117 anotações** distribuídas em **4.608 imagens** de 5 categorias de animais domésticos: cachorro, gato, ovelha, cavalo e bovino. Cada instância possui até **20 keypoints anatômicos** anotados com coordenadas (x, y) e um flag de visibilidade.

### 1.1 Distribuição de Anotações por Categoria

![Distribuição por Categoria](figures/category_distribution.png)

O dataset apresenta uma distribuição desbalanceada entre as categorias. Cachorros dominam com 1.771 anotações (28,9%), seguidos por gatos (1.466, 24,0%), ovelhas (1.078, 17,6%), cavalos (960, 15,7%) e bovinos com 842 anotações (13,8%). A diferença de mais de 2x entre a maior e menor categoria reflete a disponibilidade de imagens no PASCAL VOC original.

### 1.2 Destaque: Imagens de Bovinos

![Destaque Bovinos](figures/cow_count_highlight.png)

> **O dataset contém 534 imagens únicas de bovinos com 842 anotações de pose.** Isso significa que algumas imagens contêm múltiplos bovinos anotados (média de 1,58 anotações por imagem). Os bovinos representam 11,6% das imagens totais do dataset.

### 1.3 Visibilidade dos Keypoints por Categoria

![Heatmap de Visibilidade](figures/keypoint_visibility_heatmap.png)

O heatmap revela padrões de visibilidade distintos entre as categorias:

- **Keypoints da cabeça** (nariz, olhos, orelhas) apresentam as maiores taxas de visibilidade em todas as categorias, indicando que a cabeça é a região mais consistentemente fotografada.
- **Cotovelos traseiros** são os keypoints menos visíveis em geral, com taxa abaixo de 50% para bovinos (41,2% esquerdo, 41,9% direito), evidenciando auto-oclusão frequente.
- **Bovinos** apresentam um perfil de visibilidade similar ao de cavalos, mas com taxas ligeiramente menores nos membros, possivelmente devido ao maior volume corporal que causa mais auto-oclusão.

### 1.4 Distribuição de Keypoints Visíveis

![Distribuição de Keypoints](figures/keypoint_distribution.png)

A distribuição do número de keypoints visíveis por instância mostra que:

- A maioria das anotações possui entre 10 e 18 keypoints visíveis.
- Bovinos têm uma mediana de 14 keypoints visíveis por instância (de 20 possíveis), com desvio padrão de 4,8.
- Apenas 26 anotações de bovinos possuem todos os 20 keypoints visíveis, representando 3,1% do total.
- Gatos e cachorros tendem a ter mais keypoints visíveis que bovinos e cavalos, possivelmente por serem fotografados mais de perto.

### 1.5 Análise das Bounding Boxes

![Análise de BBoxes](figures/bbox_analysis.png)

A análise das bounding boxes mostra que cavalos e bovinos possuem as maiores áreas, refletindo seu porte nas imagens. A média das bounding boxes de bovinos é de 306x260 pixels, com uma área média de 82.256 pixels². As dimensões variáveis indicam diversidade de escalas e distâncias da câmera.

---

## 2. Filtragem de Bovinos e Pipeline de Processamento

### 2.1 Filtragem do Dataset

O dataset foi filtrado para manter apenas instâncias com `category_id == 5` (cow), resultando em **842 anotações** de bovinos. Cada anotação contém:

- Coordenadas da bounding box `[x, y, largura, altura]`
- Array de 20 keypoints no formato `[x, y, visibilidade]`
- Número de keypoints visíveis

### 2.2 Pipeline de Processamento

![Pipeline](figures/pipeline_overview.png)

O pipeline de processamento de imagem para pose estimation de bovinos consiste em 5 etapas sequenciais, descritas em detalhes abaixo com um exemplo passo-a-passo.

### 2.3 Exemplo Detalhado Passo-a-Passo

#### Passo 1: Carregamento da Imagem Original

A imagem bruta é carregada do disco e convertida de BGR (formato OpenCV) para RGB.

![Imagem Original](figures/sample_cow_original.png)

#### Passo 2: Extração dos Keypoints

Os 20 keypoints são extraídos do arquivo de anotações JSON. Cada keypoint possui coordenadas (x, y) e um flag de visibilidade (0 = não anotado, 1 = visível). A tabela abaixo mostra os dados extraídos para a imagem exemplo:

| Keypoint | Região Anatômica | Descrição |
|----------|-------------------|-----------|
| left_eye / right_eye | Cabeça | Posição dos olhos |
| nose | Cabeça | Ponta do focinho |
| left_ear / right_ear | Cabeça | Base das orelhas |
| throat | Corpo | Região da garganta |
| withers | Corpo | Cernelha (junção pescoço-dorso) |
| tailbase | Corpo | Base da cauda |
| left/right_front_elbow | Pernas dianteiras | Articulação do cotovelo |
| left/right_front_knee | Pernas dianteiras | Articulação do joelho |
| left/right_front_paw | Pernas dianteiras | Extremidade da pata |
| left/right_back_elbow | Pernas traseiras | Articulação do cotovelo |
| left/right_back_knee | Pernas traseiras | Articulação do joelho |
| left/right_back_paw | Pernas traseiras | Extremidade da pata |

#### Passo 3: Desenho dos Keypoints na Imagem

Cada keypoint visível é desenhado como um círculo colorido de acordo com sua região anatômica (cabeça em vermelho, corpo em turquesa, pernas em tons distintos).

![Keypoints](figures/sample_cow_keypoints.png)

#### Passo 4: Desenho do Esqueleto

Conexões são traçadas entre pares de keypoints visíveis, formando o esqueleto que representa a pose do animal. O esqueleto inclui 20 conexões cobrindo cabeça, coluna e as 4 pernas.

![Esqueleto](figures/sample_cow_skeleton.png)

#### Passo 5: Pré-processamento

A imagem é redimensionada para um tamanho padrão (256x256 pixels) e os valores de pixel são normalizados para o intervalo [0, 1]. As coordenadas dos keypoints são ajustadas proporcionalmente ao novo tamanho.

![Pré-processamento](figures/sample_cow_processed.png)

### 2.4 Galeria de Exemplos

Abaixo, uma galeria com 9 exemplos de bovinos processados pelo pipeline, demonstrando a variedade de poses e orientações:

![Galeria](figures/cow_gallery.png)

---

## 3. Resultados Finais

### 3.1 Visibilidade dos Keypoints em Bovinos

![Visibilidade por Keypoint](figures/cow_visibility_per_keypoint.png)

A análise de visibilidade revela uma hierarquia clara:

- **Alta visibilidade (>70%):** Nariz (85,4%), garganta (81,6%), cernelha (80,2%), orelhas (~75%), olhos (~67%)
- **Visibilidade média (50-70%):** Joelhos dianteiros (~64%), base da cauda (63,5%), joelhos traseiros (~59%), cotovelos dianteiros (~56%), patas (~53%)
- **Baixa visibilidade (<50%):** Cotovelos traseiros (~41%)

Os cotovelos traseiros são os keypoints mais frequentemente oclusos, o que é consistente com a anatomia bovina - quando vistos de lado, as patas traseiras frequentemente ficam parcialmente escondidas pelo corpo.

### 3.2 Heatmap de Densidade dos Keypoints

![Heatmap](figures/keypoint_heatmap.png)

O heatmap de densidade mostra a distribuição espacial dos keypoints normalizados pela bounding box. Os pontos se concentram em regiões anatomicamente esperadas: cabeça no topo, patas na parte inferior e corpo no centro.

### 3.3 Distribuição Espacial por Keypoint

![Grid de Heatmaps](figures/per_keypoint_heatmap_grid.png)

A visualização individual de cada keypoint revela padrões espaciais consistentes. Os keypoints da cabeça apresentam distribuições compactas no canto superior, enquanto as patas se distribuem mais amplamente na parte inferior, refletindo a variação de postura dos membros.

### 3.4 Clustering de Poses

![Clusters de Pose](figures/pose_clustering.png)

A análise de clustering (KMeans com k=4) identificou 4 poses predominantes nos bovinos, que correspondem a diferentes orientações do animal em relação à câmera:

- **Cluster 1:** Bovino visto lateralmente (orientação para a esquerda)
- **Cluster 2:** Bovino visto lateralmente (orientação para a direita)
- **Cluster 3:** Bovino em ângulo parcial ou três-quartos
- **Cluster 4:** Bovino em pose compacta ou parcialmente ocluso

### 3.5 Análise de Escala e Proporção

![Escala](figures/cow_scale_analysis.png)

A distribuição do aspect ratio das bounding boxes apresenta uma mediana próxima de 1.2, indicando que bovinos tendem a ser ligeiramente mais largos do que altos nas imagens. A área das bounding boxes varia amplamente, indicando diversidade de distâncias da câmera.

### 3.6 Análise de Co-oclusão

![Co-oclusão](figures/occlusion_analysis.png)

A matriz de co-oclusão revela padrões claros: quando um keypoint traseiro está oculto, os outros keypoints traseiros do mesmo lado também tendem a estar. Isso sugere que a oclusão nos bovinos é predominantemente lateral - quando o animal está voltado para um lado, os membros do lado oposto ficam ocultos.

### 3.7 Tabela de Estatísticas Resumo

![Estatísticas](figures/summary_statistics.png)

| Métrica | Valor |
|---------|-------|
| Total de imagens de bovinos | 534 |
| Total de anotações de bovinos | 842 |
| Anotações por imagem (média) | 1,58 |
| Keypoints visíveis por instância (média) | 12,5 |
| Keypoints visíveis por instância (mediana) | 14 |
| Keypoints visíveis por instância (desvio padrão) | 4,8 |
| Keypoint mais visível | Nariz (85,4%) |
| Keypoint menos visível | Cotovelo Tras. Esq. (41,2%) |
| Instâncias totalmente anotadas (20/20) | 26 |
| Largura média da BBox | 306 px |
| Altura média da BBox | 260 px |
| Área média da BBox | 82.256 px² |
| Clusters de pose identificados | 4 |

### 3.8 Galeria de Resultados Finais

![Resultados](figures/results_gallery.png)

---

## 4. Conclusões

### 4.1 Principais Aprendizados

- **Formato COCO para anotações de pose:** O padrão COCO com keypoints representados como arrays `[x, y, visibility]` é eficiente, amplamente adotado e bem suportado por frameworks como MMPose e YOLOv8, facilitando a integração com pipelines de deep learning.

- **20 keypoints anatômicos:** A representação com 20 pontos anatômicos (olhos, orelhas, nariz, garganta, cernelha, base da cauda, cotovelos, joelhos e patas) cobre adequadamente a estrutura corporal dos bovinos, permitindo identificar posição da cabeça, orientação do corpo e postura dos membros.

- **Importância da visibilidade:** A análise mostrou que, em média, apenas 12,5 de 20 keypoints são visíveis em cada instância de bovino. Auto-oclusão e oclusão por outros objetos são desafios reais que qualquer modelo de pose estimation precisa considerar.

- **Normalização é essencial:** A normalização das coordenadas pela bounding box permite comparar poses entre animais de diferentes tamanhos e distâncias da câmera, possibilitando análises estatísticas como clustering e detecção de padrões.

- **Clustering revela padrões:** Mesmo com técnicas simples como KMeans, foi possível identificar 4 orientações predominantes nos bovinos, mostrando que os dados possuem estrutura explorável para classificação de comportamento.

### 4.2 Limitações do Trabalho

- **Tamanho do dataset para bovinos:** Com 842 anotações em 534 imagens, o conjunto de bovinos é relativamente pequeno para treinar modelos robustos de deep learning do zero. Técnicas de transfer learning e data augmentation seriam necessárias.

- **Ground-truth vs. inferência:** Este trabalho utilizou as anotações manuais (ground-truth) para demonstrar o pipeline, não um modelo de inferência treinado. Os resultados representam o cenário ideal de uma pose estimation perfeita.

- **Imagens estáticas:** O dataset contém apenas imagens individuais, sem sequências temporais ou vídeos, o que limita aplicações que dependem de rastreamento temporal.

- **Ambiente variado, mas limitado:** As imagens vêm do PASCAL VOC, que pode não representar todas as condições de campo encontradas na pecuária real (iluminação noturna, câmeras aéreas, aglomerações de rebanho).

- **Keypoints genéricos:** Os 20 keypoints são compartilhados entre todas as 5 espécies, podendo não capturar características específicas de bovinos como posição de chifres ou focinho detalhado.

### 4.3 Sugestões de Trabalhos Futuros

- **Fine-tuning de modelos pré-treinados:** Treinar modelos como HRNet, ViTPose ou YOLOv8-Pose especificamente para bovinos, utilizando transfer learning a partir de modelos pré-treinados em COCO humano ou no próprio Animal Pose Dataset completo.

- **Data augmentation:** Aplicar técnicas de aumento de dados (rotação, flip horizontal, mudança de escala, alteração de cor e brilho) para expandir efetivamente o conjunto de treinamento.

- **Aplicação em vídeo:** Estender para estimação de pose em vídeo com tracking temporal, permitindo análise de movimento e comportamento ao longo do tempo.

- **Classificação de comportamento:** Utilizar as poses estimadas como features para classificar comportamentos como caminhando, pastando, deitado ou mancando, auxiliando na pecuária de precisão.

- **Detecção de anomalias:** Identificar poses atípicas que possam indicar problemas de saúde, como claudicação ou desconforto, possibilitando intervenção veterinária precoce.

- **Dataset específico e ampliado:** Criar um dataset maior e mais diverso para bovinos, incluindo raças variadas (Nelore, Angus, Holandesa), condições de iluminação diversas, câmeras de vigilância e anotações mais detalhadas.

---

## Referências

- Cao, J., Tang, H., Fang, H.S., Shen, X., Lu, C., & Tai, Y.W. (2019). Cross-Domain Adaptation for Animal Pose Estimation. *ICCV 2019*.
- [Animal Pose Dataset - Site Oficial](https://sites.google.com/view/animal-pose/)
- [Animal Pose Dataset - Kaggle](https://www.kaggle.com/datasets/bloodaxe/animal-pose-dataset)
- [MMPose - OpenMMLab](https://github.com/open-mmlab/mmpose)
