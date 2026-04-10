# Alternative Strategies for Bovine Pose Estimation

**Date:** 2026-04-10
**Status:** Approved

## Context

The `main` branch has a complete bovine pose estimation project using the Animal Pose Dataset with ground-truth annotations, static matplotlib/seaborn visualizations, KMeans clustering, and standard preprocessing. The user wants two additional branches with fundamentally different methodologies, each covering the same 4 sections (EDA, Pipeline, Results, Conclusions).

**Constraints:**
- CPU-only execution (< 10 min per branch)
- Same dataset (Animal Pose Dataset via kagglehub)
- Same 4-section structure (EDA, Pipeline, Results, Conclusions)
- Same deliverables: notebook + README + figures
- Each branch is a complete reimplementation, not an incremental change

## Branch A: `strategy/statistical-interactive`

### Philosophy
"What can rigorous statistics and interactive exploration reveal about bovine poses?"

### Extra Dependencies
- `plotly` (interactive visualizations)
- `umap-learn` (non-linear dimensionality reduction)

### Section 1 - Exploratory Data Analysis
- Interactive Plotly bar chart for category distribution (with hover details)
- Cross-species statistical tests:
  - Kruskal-Wallis test on visible keypoint counts across species
  - Chi-squared test on keypoint visibility patterns
- Interactive Plotly heatmap of keypoint visibility by category
- Violin plots (replacing boxplots) for keypoint count distributions
- P-values and effect sizes reported in formatted tables

### Section 2 - Processing Pipeline
Pipeline: Raw Keypoints -> Impute missing (zero/mean) -> Normalize by bbox -> Procrustes alignment -> PCA/UMAP embedding

- **Missing keypoint handling:** Impute invisible keypoints with category mean position
- **PCA:** On flattened 40-dim keypoint vectors (20 keypoints x 2 coords), extract top components
- **UMAP:** 2D non-linear embedding of the pose space for visualization
- **Procrustes alignment:** Translate, scale, rotate all poses to canonical orientation before comparison
- Pipeline overview diagram with processing steps

### Section 3 - Results
- Interactive 3D PCA scatter plot (colored by cluster assignment)
- DBSCAN clustering (automatic k, outlier detection) on normalized poses
- Hierarchical clustering dendrogram with optimal cut
- Silhouette score comparison table: KMeans vs DBSCAN vs Hierarchical
- Outlier pose visualization (DBSCAN noise points with their images)
- Interactive UMAP 2D scatter with hover showing cow thumbnails
- Feature correlation matrix between pose dimensions

### Section 4 - Conclusions
- Comparison of clustering methods: which found more meaningful groups
- Anatomical interpretation of top PCA components
- Statistical significance of cross-species pose differences
- Advantages of interactive exploration for pose analysis

### Figures (~18)
- `category_distribution_interactive.png` (screenshot of Plotly chart)
- `statistical_tests_table.png`
- `visibility_heatmap_interactive.png`
- `violin_keypoint_distribution.png`
- `pipeline_overview.png`
- `procrustes_alignment_example.png`
- `pca_variance_explained.png`
- `pca_3d_scatter.png`
- `umap_2d_scatter.png`
- `dbscan_clusters.png`
- `hierarchical_dendrogram.png`
- `silhouette_comparison.png`
- `outlier_poses.png`
- `feature_correlation_matrix.png`
- `cluster_pose_means.png`
- `cross_species_pca.png`
- `summary_statistics.png`
- `results_gallery.png`

---

## Branch B: `strategy/biomechanical`

### Philosophy
"What can animal science and biomechanics learn from these keypoints?"

### Extra Dependencies
- None beyond what's in requirements.txt (numpy, scipy are sufficient for geometric computations)

### Section 1 - Exploratory Data Analysis
- Anatomical region grouping: head (5 kp), spine (3 kp), forelimbs (6 kp), hindlimbs (6 kp)
- Visibility analysis by anatomical region (aggregated, not per-keypoint)
- Body proportion distributions across species: leg/torso ratios
- Bilateral symmetry index per instance (distance between mirrored left/right keypoint pairs)
- Bbox aspect ratio correlated with predominant pose type

### Section 2 - Processing Pipeline
Pipeline: Raw Keypoints -> Compute joint angles -> Compute segment distances -> Compute ratios -> Classify pose state

- **Joint angles (8):** neck angle (throat-withers-nose), left/right shoulder (withers-elbow-knee), left/right hip (tailbase-back_elbow-back_knee), left/right front knee (elbow-knee-paw), left/right back knee (back_elbow-back_knee-back_paw)
- **Segment distances:** withers-tailbase (torso), elbow-paw (leg), eye-eye (head width), ear-ear (head width)
- **Proportion ratios:** forelimb/hindlimb, head/body, leg/torso
- **Symmetry score:** Mean absolute difference between mirrored keypoint pairs, normalized by bbox
- Pipeline overview diagram with anatomical feature extraction steps

### Section 3 - Results
- Joint angle distribution histograms (one subplot per angle)
- Rule-based pose state classification:
  - "Standing" — legs extended (knee angles > 150deg), torso ~horizontal
  - "Grazing" — head below withers (neck angle < 120deg)
  - "Walking" — asymmetric leg positions (left vs right leg angle difference > 20deg)
  - "Turning" — lateral torso curvature (withers offset from throat-tailbase line)
- Pose state distribution pie chart
- Symmetry heatmap: which keypoint pairs are most/least symmetric
- Body proportion radar charts per pose state
- Angle-visibility correlation matrix
- Anatomical measurement summary table (mean, std, min, max for all metrics)
- Example images annotated with angles and measurements

### Section 4 - Conclusions
- Which geometric features best discriminate pose states
- Typical joint angle ranges for bovines (biomechanical reference)
- Applications for precision livestock farming (lameness detection, behavior monitoring)
- Limitations of 2D angle estimation from monocular images

### Figures (~18)
- `anatomical_regions.png`
- `region_visibility.png`
- `body_proportions_cross_species.png`
- `symmetry_distribution.png`
- `pipeline_overview.png`
- `angle_computation_example.png`
- `joint_angle_distributions.png`
- `pose_state_classification.png`
- `pose_state_distribution.png`
- `symmetry_heatmap.png`
- `proportion_radar_charts.png`
- `angle_correlation_matrix.png`
- `measurement_summary_table.png`
- `annotated_example_standing.png`
- `annotated_example_grazing.png`
- `annotated_example_walking.png`
- `cow_gallery.png`
- `results_gallery.png`

---

## Implementation Strategy

1. Create two git worktrees from `main`:
   - `/Users/davibasa/pond_goya_1004-statistical` on branch `strategy/statistical-interactive`
   - `/Users/davibasa/pond_goya_1004-biomechanical` on branch `strategy/biomechanical`
2. Each worktree gets its own `requirements.txt` (with extra deps), fully rewritten notebook, new figures, and rewritten README
3. Data symlink (`data/animalpose`) must be set up in each worktree
4. Execute notebooks in each worktree to generate figures
5. Commit and push each branch
