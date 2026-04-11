# Alternative Bovine Pose Estimation Strategies - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create two git worktree branches with fundamentally different methodologies for bovine pose estimation, each with a complete notebook, README, and figures.

**Architecture:** Two independent branches from `main` — Branch A (`strategy/statistical-interactive`) uses PCA/UMAP/DBSCAN with Plotly interactive charts; Branch B (`strategy/biomechanical`) uses joint angle computation, body proportion analysis, and rule-based pose state classification. Both share the same dataset and 4-section structure.

**Tech Stack:** Python 3.14, numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, cv2, Pillow + Branch A: plotly, umap-learn + Branch B: no extra deps

---

## File Structure

### Branch A: `strategy/statistical-interactive`
- Modify: `requirements.txt` (add plotly, umap-learn, kaleido)
- Create: `bovine_pose_estimation.ipynb` (full rewrite — ~33 cells)
- Create: `README.md` (full rewrite)
- Create: `figures/` (18 new PNGs)

### Branch B: `strategy/biomechanical`
- Create: `bovine_pose_estimation.ipynb` (full rewrite — ~33 cells)
- Create: `README.md` (full rewrite)
- Create: `figures/` (18 new PNGs)

---

## Phase 1: Infrastructure Setup

### Task 1: Create worktrees and install dependencies

**Files:**
- Create: worktree at `/Users/davibasa/pond_goya_1004-statistical` on branch `strategy/statistical-interactive`
- Create: worktree at `/Users/davibasa/pond_goya_1004-biomechanical` on branch `strategy/biomechanical`

- [ ] **Step 1: Create Branch A worktree**

```bash
cd /Users/davibasa/pond_goya_1004
git worktree add -b strategy/statistical-interactive /Users/davibasa/pond_goya_1004-statistical main
```

- [ ] **Step 2: Create Branch B worktree**

```bash
cd /Users/davibasa/pond_goya_1004
git worktree add -b strategy/biomechanical /Users/davibasa/pond_goya_1004-biomechanical main
```

- [ ] **Step 3: Symlink data in both worktrees**

```bash
mkdir -p /Users/davibasa/pond_goya_1004-statistical/data
ln -s /Users/davibasa/.cache/kagglehub/datasets/bloodaxe/animal-pose-dataset/versions/1 /Users/davibasa/pond_goya_1004-statistical/data/animalpose

mkdir -p /Users/davibasa/pond_goya_1004-biomechanical/data
ln -s /Users/davibasa/.cache/kagglehub/datasets/bloodaxe/animal-pose-dataset/versions/1 /Users/davibasa/pond_goya_1004-biomechanical/data/animalpose
```

- [ ] **Step 4: Install extra deps for Branch A in the shared venv**

```bash
/Users/davibasa/pond_goya_1004/.venv/bin/pip install plotly umap-learn kaleido
```

(`kaleido` is needed for Plotly static image export to PNG)

- [ ] **Step 5: Create figures directories**

```bash
mkdir -p /Users/davibasa/pond_goya_1004-statistical/figures
mkdir -p /Users/davibasa/pond_goya_1004-biomechanical/figures
```

- [ ] **Step 6: Verify setup**

```bash
ls -la /Users/davibasa/pond_goya_1004-statistical/data/animalpose/keypoints.json
ls -la /Users/davibasa/pond_goya_1004-biomechanical/data/animalpose/keypoints.json
/Users/davibasa/pond_goya_1004/.venv/bin/python -c "import plotly, umap; print('OK')"
```

Expected: both files exist, imports succeed.

---

## Phase 2: Branch A — Statistical & Interactive Analysis

### Task 2: Write Branch A notebook — Setup + Data Loading (Cells 0-4)

**Files:**
- Create: `/Users/davibasa/pond_goya_1004-statistical/bovine_pose_estimation.ipynb`

Write the notebook programmatically using `nbformat`. This task covers cells 0-4 (markdown title, setup markdown, imports, constants, data loading).

- [ ] **Step 1: Create the notebook with setup cells**

Write cells 0-4 to the notebook file. The imports cell must include:
```python
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns
import cv2
from PIL import Image
from collections import defaultdict, Counter
from scipy import stats
from scipy.ndimage import gaussian_filter
from scipy.spatial import procrustes
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import umap
```

Constants cell: same `KEYPOINT_NAMES`, `KEYPOINT_NAMES_PT`, `SKELETON_FULL`, `REGION_COLORS`, `KP_REGION`, `CATEGORY_NAMES`, `CATEGORY_NAMES_PT` as main branch.

Data loading cell: identical to main branch (load `keypoints.json`, build DataFrame with `image_id`, `category_id`, `category_name`, `bbox_*`, `num_visible_keypoints`, `keypoints_raw`).

### Task 3: Write Branch A notebook — Section 1 EDA (Cells 5-11)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-statistical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Cell 5 — Section 1 markdown header**

- [ ] **Step 2: Cell 6 — Interactive Plotly bar chart for category distribution**

Use `plotly.express.bar` with hover data showing image count and percentage. Export static PNG via `fig.write_image('figures/category_distribution_interactive.png')`. Also display inline with `fig.show()`.

- [ ] **Step 3: Cell 7 — Cross-species statistical tests**

Compute:
- Kruskal-Wallis H-test on `num_visible_keypoints` grouped by `category_name` using `scipy.stats.kruskal`
- For each keypoint, chi-squared test on visibility (visible vs not) across categories using `scipy.stats.chi2_contingency`
- Format results as a pandas DataFrame table with columns: Test, Statistic, p-value, Significant (Yes/No at alpha=0.05)
- Render table as matplotlib figure, save to `figures/statistical_tests_table.png`

- [ ] **Step 4: Cell 8 — Interactive Plotly heatmap of keypoint visibility**

Build a 5x20 matrix (categories x keypoints) of visibility percentages. Use `plotly.graph_objects.Heatmap` with hover showing exact percentages. Export to `figures/visibility_heatmap_interactive.png`.

- [ ] **Step 5: Cell 9 — Violin plots for keypoint distributions**

Use `seaborn.violinplot` showing distribution of `num_visible_keypoints` per category. Highlight cow category. Save to `figures/violin_keypoint_distribution.png`.

- [ ] **Step 6: Cell 10 — Summary table with p-values and effect sizes**

Compute effect sizes (eta-squared for Kruskal-Wallis, Cramér's V for chi-squared). Create summary matplotlib table figure. Save to `figures/effect_sizes_table.png`.

- [ ] **Step 7: Cell 11 — EDA description markdown**

### Task 4: Write Branch A notebook — Section 2 Pipeline (Cells 12-19)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-statistical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Cell 12 — Section 2 markdown header**

- [ ] **Step 2: Cell 13 — Filter to cows + pipeline overview diagram**

Filter `cow_df = df[df['category_name'] == 'cow'].copy()`. Create pipeline diagram using matplotlib patches/arrows: `Raw Keypoints → Impute Missing → Normalize by BBox → Procrustes Align → PCA/UMAP Embed`. Save to `figures/pipeline_overview.png`.

- [ ] **Step 3: Cell 14 — Missing keypoint imputation function**

```python
def impute_missing_keypoints(cow_df):
    """Impute invisible keypoints with category mean position (normalized by bbox)."""
    all_kps = []
    for _, row in cow_df.iterrows():
        kps = np.array(row['keypoints_raw'])
        bx, by, bw, bh = row['bbox_x'], row['bbox_y'], row['bbox_w'], row['bbox_h']
        norm_kps = np.zeros((20, 2))
        vis = kps[:, 2]
        for j in range(20):
            if vis[j] > 0:
                norm_kps[j, 0] = (kps[j, 0] - bx) / bw
                norm_kps[j, 1] = (kps[j, 1] - by) / bh
        all_kps.append((norm_kps, vis))
    
    # Compute mean positions from visible keypoints
    mean_pos = np.zeros((20, 2))
    counts = np.zeros(20)
    for norm_kps, vis in all_kps:
        for j in range(20):
            if vis[j] > 0:
                mean_pos[j] += norm_kps[j]
                counts[j] += 1
    mean_pos /= np.maximum(counts, 1)[:, None]
    
    # Impute
    imputed = []
    for norm_kps, vis in all_kps:
        result = norm_kps.copy()
        for j in range(20):
            if vis[j] == 0:
                result[j] = mean_pos[j]
        imputed.append(result)
    
    return np.array(imputed), mean_pos  # (N, 20, 2), (20, 2)
```

- [ ] **Step 4: Cell 15 — Procrustes alignment function**

```python
def procrustes_align(poses, reference=None):
    """Align all poses to a reference using Procrustes analysis."""
    if reference is None:
        reference = poses.mean(axis=0)
    aligned = np.zeros_like(poses)
    disparities = []
    for i in range(len(poses)):
        mtx1, mtx2, disp = procrustes(reference, poses[i])
        aligned[i] = mtx2
        disparities.append(disp)
    return aligned, np.array(disparities)
```

- [ ] **Step 5: Cell 16 — PCA analysis**

Run PCA on flattened aligned poses (N x 40). Show variance explained bar + cumulative line chart. Save to `figures/pca_variance_explained.png`.

- [ ] **Step 6: Cell 17 — UMAP embedding**

Run UMAP(n_components=2, random_state=42) on aligned poses. Store for later visualization.

- [ ] **Step 7: Cell 18 — Procrustes alignment example visualization**

Show 4 random cow poses before and after Procrustes alignment side by side. Save to `figures/procrustes_alignment_example.png`.

- [ ] **Step 8: Cell 19 — Pipeline description markdown**

### Task 5: Write Branch A notebook — Section 3 Results (Cells 20-30)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-statistical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Cell 20 — Section 3 markdown header**

- [ ] **Step 2: Cell 21 — Interactive 3D PCA scatter**

Use `plotly.express.scatter_3d` on the first 3 PCA components. Color by DBSCAN cluster label (compute DBSCAN first). Export to `figures/pca_3d_scatter.png`.

- [ ] **Step 3: Cell 22 — DBSCAN clustering**

Run `DBSCAN(eps=0.5, min_samples=5)` on PCA-reduced data (first 10 components). Tune eps using nearest-neighbor distance plot. Visualize clusters in UMAP space. Save to `figures/dbscan_clusters.png`.

- [ ] **Step 4: Cell 23 — Hierarchical clustering dendrogram**

Use `scipy.cluster.hierarchy.linkage(method='ward')` and `dendrogram`. Color branches. Save to `figures/hierarchical_dendrogram.png`.

- [ ] **Step 5: Cell 24 — Silhouette score comparison**

Compare KMeans(k=4), DBSCAN, and Hierarchical(k=4) silhouette scores. Create bar chart. Save to `figures/silhouette_comparison.png`.

- [ ] **Step 6: Cell 25 — Outlier pose visualization**

Show the DBSCAN noise points (label=-1) with their actual cow images. Save to `figures/outlier_poses.png`.

- [ ] **Step 7: Cell 26 — UMAP 2D scatter (static version for README)**

Matplotlib scatter of UMAP embeddings colored by DBSCAN cluster, with cluster centroids marked. Save to `figures/umap_2d_scatter.png`.

- [ ] **Step 8: Cell 27 — Feature correlation matrix**

Compute correlation between PCA components, num_visible_keypoints, bbox_area. Use seaborn heatmap. Save to `figures/feature_correlation_matrix.png`.

- [ ] **Step 9: Cell 28 — Cluster mean poses visualization**

For each cluster, compute the mean pose and draw it as skeleton overlay. 2x2 grid. Save to `figures/cluster_pose_means.png`.

- [ ] **Step 10: Cell 29 — Cross-species PCA comparison**

Run PCA on ALL species (not just cows). Plot in 2D PCA space colored by species. Save to `figures/cross_species_pca.png`.

- [ ] **Step 11: Cell 30 — Summary statistics table + results gallery**

Matplotlib rendered tables of key statistics. Save to `figures/summary_statistics.png` and `figures/results_gallery.png`.

### Task 6: Write Branch A notebook — Section 4 Conclusions (Cells 31-33)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-statistical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Write conclusion markdown cells**

Cell 31: Section 4 header markdown
Cell 32: Conclusions markdown covering:
- Comparison of clustering methods (DBSCAN vs KMeans vs Hierarchical)
- Anatomical interpretation of PCA components
- Statistical significance of cross-species differences (Kruskal-Wallis results)
- Advantages of interactive Plotly exploration
- Limitations and future work

Cell 33: References markdown

### Task 7: Write Branch A README.md

**Files:**
- Create: `/Users/davibasa/pond_goya_1004-statistical/README.md`

- [ ] **Step 1: Write complete README**

Structure:
```
# Bovine Pose Estimation - Statistical & Interactive Analysis
## Setup (requirements + extra deps)
## 1. Análise Exploratória de Dados
  - Interactive charts description
  - Statistical tests results
  - Embedded figures
## 2. Pipeline de Processamento Estatístico
  - Pipeline diagram
  - Imputation, Procrustes, PCA, UMAP explanations
## 3. Resultados Finais
  - Clustering comparison
  - Outlier detection
  - Cross-species analysis
## 4. Conclusões
## Referências
```

Each section embeds the corresponding figures from `figures/`.

### Task 8: Update Branch A requirements.txt

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-statistical/requirements.txt`

- [ ] **Step 1: Add extra dependencies**

Append `plotly`, `umap-learn`, `kaleido` to `requirements.txt`.

### Task 9: Execute Branch A notebook and commit

- [ ] **Step 1: Execute the notebook**

```bash
cd /Users/davibasa/pond_goya_1004-statistical
/Users/davibasa/pond_goya_1004/.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=bovine_venv --ExecutePreprocessor.timeout=600 bovine_pose_estimation.ipynb --output bovine_pose_estimation.ipynb
```

- [ ] **Step 2: Verify all 18 figures generated**

```bash
ls -la /Users/davibasa/pond_goya_1004-statistical/figures/*.png | wc -l
```

Expected: 18 files

- [ ] **Step 3: Commit and push**

```bash
cd /Users/davibasa/pond_goya_1004-statistical
git add requirements.txt bovine_pose_estimation.ipynb README.md figures/
git commit -m "feat: statistical & interactive bovine pose estimation (PCA, UMAP, DBSCAN, Plotly)"
git push -u origin strategy/statistical-interactive
```

---

## Phase 3: Branch B — Biomechanical & Geometric Analysis

### Task 10: Write Branch B notebook — Setup + Data Loading (Cells 0-4)

**Files:**
- Create: `/Users/davibasa/pond_goya_1004-biomechanical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Create the notebook with setup cells**

Write cells 0-4. The imports cell:
```python
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns
import cv2
from PIL import Image
from collections import defaultdict, Counter
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')
```

Constants cell: same `KEYPOINT_NAMES`, `KEYPOINT_NAMES_PT`, `SKELETON_FULL`, `REGION_COLORS`, `KP_REGION`, `CATEGORY_NAMES`, `CATEGORY_NAMES_PT` as main branch.

**Additional constants for biomechanics:**
```python
# Anatomical region grouping
ANATOMICAL_REGIONS = {
    'head': [0, 1, 2, 3, 4],           # L_Eye, R_Eye, Nose, L_Ear, R_Ear
    'spine': [17, 18, 19],              # Throat, Withers, Tailbase
    'forelimbs': [5, 6, 9, 10, 13, 14], # L/R Front Elbow, Knee, Paw
    'hindlimbs': [7, 8, 11, 12, 15, 16] # L/R Back Elbow, Knee, Paw
}

ANATOMICAL_REGIONS_PT = {
    'Cabeça': [0, 1, 2, 3, 4],
    'Coluna': [17, 18, 19],
    'Membros Dianteiros': [5, 6, 9, 10, 13, 14],
    'Membros Traseiros': [7, 8, 11, 12, 15, 16]
}

# Joint angle definitions: (point_a, vertex, point_b)
JOINT_ANGLES = {
    'neck': (2, 17, 18),               # Nose-Throat-Withers
    'left_shoulder': (17, 5, 9),        # Throat-L_F_Elbow-L_F_Knee (replaced Withers with Throat for proximity)
    'right_shoulder': (17, 6, 10),      # Throat-R_F_Elbow-R_F_Knee
    'left_hip': (19, 7, 11),            # Tailbase-L_B_Elbow-L_B_Knee
    'right_hip': (19, 8, 12),           # Tailbase-R_B_Elbow-R_B_Knee
    'left_front_knee': (5, 9, 13),      # L_F_Elbow-L_F_Knee-L_F_Paw
    'right_front_knee': (6, 10, 14),    # R_F_Elbow-R_F_Knee-R_F_Paw
    'left_back_knee': (7, 11, 15),      # L_B_Elbow-L_B_Knee-L_B_Paw
    'right_back_knee': (8, 12, 16),     # R_B_Elbow-R_B_Knee-R_B_Paw
}

JOINT_ANGLES_PT = {
    'neck': 'Pescoço',
    'left_shoulder': 'Ombro Esq.',
    'right_shoulder': 'Ombro Dir.',
    'left_hip': 'Quadril Esq.',
    'right_hip': 'Quadril Dir.',
    'left_front_knee': 'Joelho Diant. Esq.',
    'right_front_knee': 'Joelho Diant. Dir.',
    'left_back_knee': 'Joelho Tras. Esq.',
    'right_back_knee': 'Joelho Tras. Dir.',
}

# Bilateral symmetry pairs (left_index, right_index)
SYMMETRY_PAIRS = [
    (0, 1),    # L_Eye, R_Eye
    (3, 4),    # L_Ear, R_Ear
    (5, 6),    # L_F_Elbow, R_F_Elbow
    (7, 8),    # L_B_Elbow, R_B_Elbow
    (9, 10),   # L_F_Knee, R_F_Knee
    (11, 12),  # L_B_Knee, R_B_Knee
    (13, 14),  # L_F_Paw, R_F_Paw
    (15, 16),  # L_B_Paw, R_B_Paw
]

SYMMETRY_PAIR_NAMES_PT = [
    'Olhos', 'Orelhas', 'Cotovelos Diant.', 'Cotovelos Tras.',
    'Joelhos Diant.', 'Joelhos Tras.', 'Patas Diant.', 'Patas Tras.'
]

# Segment distance definitions: (point_a, point_b, name)
BODY_SEGMENTS = {
    'torso': (18, 19),           # Withers-Tailbase
    'neck': (17, 18),            # Throat-Withers
    'head_width': (0, 1),        # L_Eye-R_Eye
    'ear_width': (3, 4),         # L_Ear-R_Ear
    'left_foreleg': (5, 13),     # L_F_Elbow-L_F_Paw
    'right_foreleg': (6, 14),    # R_F_Elbow-R_F_Paw
    'left_hindleg': (7, 15),     # L_B_Elbow-L_B_Paw
    'right_hindleg': (8, 16),    # R_B_Elbow-R_B_Paw
}
```

Data loading cell: identical to main branch.

### Task 11: Write Branch B notebook — Section 1 EDA (Cells 5-11)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-biomechanical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Cell 5 — Section 1 markdown header**

- [ ] **Step 2: Cell 6 — Anatomical region grouping visualization**

Show a reference cow skeleton with regions color-coded (head=red, spine=turquoise, forelimbs=blue, hindlimbs=yellow). Use one sample cow image. Save to `figures/anatomical_regions.png`.

- [ ] **Step 3: Cell 7 — Visibility by anatomical region**

For each category, compute mean visibility per region (average of constituent keypoints' visibility). Bar chart grouped by region and species. Save to `figures/region_visibility.png`.

- [ ] **Step 4: Cell 8 — Body proportion distributions across species**

For instances with sufficient visible keypoints, compute torso length (withers-tailbase distance) and average leg length. Plot leg/torso ratio distribution per species using boxplots. Save to `figures/body_proportions_cross_species.png`.

- [ ] **Step 5: Cell 9 — Bilateral symmetry index**

For each instance, compute symmetry score: mean of absolute differences between mirrored keypoint pair positions (normalized by bbox). Histogram of symmetry scores for cows. Save to `figures/symmetry_distribution.png`.

- [ ] **Step 6: Cell 10 — Bbox aspect ratio vs pose relationship**

Scatter plot of bbox aspect ratio vs symmetry score, colored by number of visible keypoints. Save (reuse for later or standalone EDA figure).

- [ ] **Step 7: Cell 11 — EDA description markdown**

### Task 12: Write Branch B notebook — Section 2 Pipeline (Cells 12-20)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-biomechanical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Cell 12 — Section 2 markdown header**

- [ ] **Step 2: Cell 13 — Filter to cows + pipeline overview diagram**

Filter `cow_df`. Create pipeline diagram: `Raw Keypoints → Compute Joint Angles → Compute Segment Distances → Compute Proportions → Classify Pose State`. Save to `figures/pipeline_overview.png`.

- [ ] **Step 3: Cell 14 — Geometric computation functions**

```python
def compute_angle(p1, vertex, p2):
    """Compute angle at vertex between p1-vertex-p2 in degrees."""
    v1 = np.array(p1) - np.array(vertex)
    v2 = np.array(p2) - np.array(vertex)
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    cos_angle = np.clip(cos_angle, -1, 1)
    return np.degrees(np.arccos(cos_angle))

def compute_distance(p1, p2):
    """Euclidean distance between two points."""
    return np.linalg.norm(np.array(p1) - np.array(p2))

def compute_joint_angles(keypoints):
    """Compute all joint angles for one instance. Returns dict of angle_name -> degrees or NaN."""
    angles = {}
    for name, (a, v, b) in JOINT_ANGLES.items():
        if keypoints[a][2] > 0 and keypoints[v][2] > 0 and keypoints[b][2] > 0:
            angles[name] = compute_angle(keypoints[a][:2], keypoints[v][:2], keypoints[b][:2])
        else:
            angles[name] = np.nan
    return angles

def compute_segment_distances(keypoints, bbox_diag=1.0):
    """Compute all segment distances normalized by bbox diagonal."""
    distances = {}
    for name, (a, b) in BODY_SEGMENTS.items():
        if keypoints[a][2] > 0 and keypoints[b][2] > 0:
            distances[name] = compute_distance(keypoints[a][:2], keypoints[b][:2]) / bbox_diag
        else:
            distances[name] = np.nan
    return distances

def compute_symmetry_score(keypoints, bbox_diag=1.0):
    """Compute bilateral symmetry score (lower = more symmetric)."""
    diffs = []
    for li, ri in SYMMETRY_PAIRS:
        if keypoints[li][2] > 0 and keypoints[ri][2] > 0:
            d = compute_distance(keypoints[li][:2], keypoints[ri][:2])
            # For perfect bilateral symmetry, mirrored pairs should be
            # equidistant from the midline. We measure distance of each
            # from the body midline (throat-tailbase line) instead.
            # Simpler approach: difference in y-coordinates (height)
            diffs.append(abs(keypoints[li][1] - keypoints[ri][1]) / bbox_diag)
    return np.mean(diffs) if diffs else np.nan

def compute_proportions(distances):
    """Compute body proportion ratios from segment distances."""
    props = {}
    avg_foreleg = np.nanmean([distances.get('left_foreleg', np.nan), distances.get('right_foreleg', np.nan)])
    avg_hindleg = np.nanmean([distances.get('left_hindleg', np.nan), distances.get('right_hindleg', np.nan)])
    torso = distances.get('torso', np.nan)
    neck = distances.get('neck', np.nan)
    
    if not np.isnan(avg_foreleg) and not np.isnan(avg_hindleg) and avg_hindleg > 0:
        props['forelimb_hindlimb_ratio'] = avg_foreleg / avg_hindleg
    else:
        props['forelimb_hindlimb_ratio'] = np.nan
    
    if not np.isnan(torso) and torso > 0:
        props['leg_torso_ratio'] = np.nanmean([avg_foreleg, avg_hindleg]) / torso
        if not np.isnan(neck):
            props['neck_torso_ratio'] = neck / torso
        else:
            props['neck_torso_ratio'] = np.nan
    else:
        props['leg_torso_ratio'] = np.nan
        props['neck_torso_ratio'] = np.nan
    
    head_w = distances.get('head_width', np.nan)
    if not np.isnan(head_w) and not np.isnan(torso) and torso > 0:
        props['head_body_ratio'] = head_w / torso
    else:
        props['head_body_ratio'] = np.nan
    
    return props
```

- [ ] **Step 4: Cell 15 — Apply computations to all cow instances**

```python
# Build biomechanical feature DataFrame
bio_records = []
for idx, row in cow_df.iterrows():
    kps = np.array(row['keypoints_raw'])
    bbox_diag = np.sqrt(row['bbox_w']**2 + row['bbox_h']**2)
    
    angles = compute_joint_angles(kps)
    distances = compute_segment_distances(kps, bbox_diag)
    symmetry = compute_symmetry_score(kps, bbox_diag)
    proportions = compute_proportions(distances)
    
    record = {
        'image_id': row['image_id'],
        'image_filename': row['image_filename'],
        'num_visible_keypoints': row['num_visible_keypoints'],
        'bbox_area': row['bbox_area'],
        'bbox_aspect_ratio': row['bbox_w'] / max(row['bbox_h'], 1),
        'symmetry_score': symmetry,
    }
    record.update({f'angle_{k}': v for k, v in angles.items()})
    record.update({f'dist_{k}': v for k, v in distances.items()})
    record.update({f'prop_{k}': v for k, v in proportions.items()})
    bio_records.append(record)

bio_df = pd.DataFrame(bio_records)
print(f'Biomechanical DataFrame: {len(bio_df)} instances, {len(bio_df.columns)} features')
print(bio_df.describe().round(2).to_string())
```

- [ ] **Step 5: Cell 16 — Pose state classification function**

```python
def classify_pose_state(angles, distances, kps):
    """Rule-based pose state classification."""
    neck_angle = angles.get('neck', np.nan)
    
    # Check if head is below withers (grazing)
    if kps[2][2] > 0 and kps[18][2] > 0:  # nose and withers visible
        if kps[2][1] > kps[18][1]:  # nose y > withers y (lower in image = grazing)
            if not np.isnan(neck_angle) and neck_angle < 120:
                return 'Pastando'
    
    # Check for walking (asymmetric leg positions)
    lf_angle = angles.get('left_front_knee', np.nan)
    rf_angle = angles.get('right_front_knee', np.nan)
    lb_angle = angles.get('left_back_knee', np.nan)
    rb_angle = angles.get('right_back_knee', np.nan)
    
    knee_angles = [a for a in [lf_angle, rf_angle, lb_angle, rb_angle] if not np.isnan(a)]
    if len(knee_angles) >= 2:
        angle_diff = max(knee_angles) - min(knee_angles)
        if angle_diff > 20:
            return 'Caminhando'
    
    # Check for turning (lateral spine curvature)
    if kps[17][2] > 0 and kps[18][2] > 0 and kps[19][2] > 0:
        throat = kps[17][:2]
        withers = kps[18][:2]
        tailbase = kps[19][:2]
        # Distance of withers from throat-tailbase line
        line_vec = tailbase - throat
        point_vec = withers - throat
        line_len = np.linalg.norm(line_vec)
        if line_len > 0:
            cross = abs(np.cross(line_vec, point_vec)) / line_len
            bbox_diag = np.sqrt((kps[:, 0].max() - kps[:, 0].min())**2 + 
                               (kps[:, 1].max() - kps[:, 1].min())**2)
            if bbox_diag > 0 and cross / bbox_diag > 0.05:
                return 'Virando'
    
    # Default: standing
    if knee_angles and np.nanmean(knee_angles) > 150:
        return 'Em Pé'
    
    return 'Em Pé'  # default
```

- [ ] **Step 6: Cell 17 — Apply classification**

```python
bio_df['pose_state'] = bio_df.apply(
    lambda row: classify_pose_state(
        {k.replace('angle_', ''): row[k] for k in bio_df.columns if k.startswith('angle_')},
        {k.replace('dist_', ''): row[k] for k in bio_df.columns if k.startswith('dist_')},
        np.array(cow_df.loc[cow_df['image_id'] == row['image_id']].iloc[0]['keypoints_raw'])
    ), axis=1
)
print(bio_df['pose_state'].value_counts())
```

- [ ] **Step 7: Cell 18 — Angle computation example visualization**

Pick one cow image and draw angle arcs on the joints. Show the image with angles annotated as colored arcs with degree labels. Save to `figures/angle_computation_example.png`.

- [ ] **Step 8: Cell 19 — Load image helper + visualization helpers**

Same `load_image`, `draw_keypoints`, `draw_skeleton` as main branch. Add `draw_angles` function that draws angle arcs on joints.

- [ ] **Step 9: Cell 20 — Pipeline description markdown**

### Task 13: Write Branch B notebook — Section 3 Results (Cells 21-31)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-biomechanical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Cell 21 — Section 3 markdown header**

- [ ] **Step 2: Cell 22 — Joint angle distribution histograms**

3x3 grid of histograms (9 joint angles). Each subplot shows the distribution with mean line and std shading. Save to `figures/joint_angle_distributions.png`.

- [ ] **Step 3: Cell 23 — Pose state classification examples**

For each pose state (Em Pé, Pastando, Caminhando, Virando), show 2 example images with skeleton and angles annotated. 2x4 grid. Save to `figures/pose_state_classification.png`.

- [ ] **Step 4: Cell 24 — Pose state distribution pie chart**

Pie chart of pose state counts. Save to `figures/pose_state_distribution.png`.

- [ ] **Step 5: Cell 25 — Symmetry heatmap**

Heatmap showing mean symmetry deviation per keypoint pair. 1x8 horizontal heatmap with pair names. Save to `figures/symmetry_heatmap.png`.

- [ ] **Step 6: Cell 26 — Body proportion radar charts**

One radar chart per pose state showing mean proportion ratios (forelimb/hindlimb, leg/torso, neck/torso, head/body). 2x2 grid. Save to `figures/proportion_radar_charts.png`.

- [ ] **Step 7: Cell 27 — Angle-visibility correlation matrix**

Seaborn heatmap: correlation between angle features and visibility count. Save to `figures/angle_correlation_matrix.png`.

- [ ] **Step 8: Cell 28 — Anatomical measurement summary table**

Matplotlib rendered table with mean, std, min, max for all angles and distances. Save to `figures/measurement_summary_table.png`.

- [ ] **Step 9: Cell 29 — Annotated examples per pose state**

3 example images for standing, grazing, walking with full annotations (skeleton + angles + measurements). Save to `figures/annotated_example_standing.png`, `figures/annotated_example_grazing.png`, `figures/annotated_example_walking.png`.

- [ ] **Step 10: Cell 30 — Cow gallery with biomechanical features**

3x3 grid of cows with skeleton + dominant angle annotations. Save to `figures/cow_gallery.png`.

- [ ] **Step 11: Cell 31 — Summary statistics + results gallery**

Summary statistics table figure. Results gallery (best examples). Save to `figures/summary_statistics.png`, `figures/results_gallery.png`.

### Task 14: Write Branch B notebook — Section 4 Conclusions (Cells 32-34)

**Files:**
- Modify: `/Users/davibasa/pond_goya_1004-biomechanical/bovine_pose_estimation.ipynb`

- [ ] **Step 1: Write conclusion markdown cells**

Cell 32: Section 4 header markdown
Cell 33: Conclusions markdown covering:
- Which geometric features best discriminate pose states
- Typical joint angle ranges for bovines (reference data from the analysis)
- Applications for precision livestock farming (lameness, behavior monitoring)
- Limitations of 2D angle estimation from monocular images
- Comparison with the main branch approach
- Future work: 3D reconstruction, temporal analysis, breed-specific models

Cell 34: References markdown

### Task 15: Write Branch B README.md

**Files:**
- Create: `/Users/davibasa/pond_goya_1004-biomechanical/README.md`

- [ ] **Step 1: Write complete README**

Structure:
```
# Bovine Pose Estimation - Análise Biomecânica e Geométrica
## Setup
## 1. Análise Exploratória de Dados
  - Anatomical region grouping
  - Region visibility analysis
  - Body proportions
  - Symmetry analysis
## 2. Pipeline de Extração de Características Biomecânicas
  - Pipeline diagram
  - Joint angle computation
  - Segment distances
  - Pose state classification rules
## 3. Resultados Finais
  - Angle distributions
  - Pose state classification results
  - Symmetry analysis
  - Proportion radar charts
  - Summary table
## 4. Conclusões
## Referências
```

### Task 16: Execute Branch B notebook and commit

- [ ] **Step 1: Execute the notebook**

```bash
cd /Users/davibasa/pond_goya_1004-biomechanical
/Users/davibasa/pond_goya_1004/.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=bovine_venv --ExecutePreprocessor.timeout=600 bovine_pose_estimation.ipynb --output bovine_pose_estimation.ipynb
```

- [ ] **Step 2: Verify all 18 figures generated**

```bash
ls -la /Users/davibasa/pond_goya_1004-biomechanical/figures/*.png | wc -l
```

Expected: 18 files

- [ ] **Step 3: Commit and push**

```bash
cd /Users/davibasa/pond_goya_1004-biomechanical
git add bovine_pose_estimation.ipynb README.md figures/
git commit -m "feat: biomechanical bovine pose estimation (joint angles, proportions, pose classification)"
git push -u origin strategy/biomechanical
```

---

## Phase 4: Final Verification

### Task 17: Verify both branches

- [ ] **Step 1: List all branches**

```bash
cd /Users/davibasa/pond_goya_1004
git branch -a
```

Expected: `main`, `strategy/statistical-interactive`, `strategy/biomechanical`

- [ ] **Step 2: Verify Branch A figures count**

```bash
ls /Users/davibasa/pond_goya_1004-statistical/figures/*.png | wc -l
```

Expected: ~18

- [ ] **Step 3: Verify Branch B figures count**

```bash
ls /Users/davibasa/pond_goya_1004-biomechanical/figures/*.png | wc -l
```

Expected: ~18

- [ ] **Step 4: Verify both READMEs reference all figures**

```bash
grep -c '\.png' /Users/davibasa/pond_goya_1004-statistical/README.md
grep -c '\.png' /Users/davibasa/pond_goya_1004-biomechanical/README.md
```
