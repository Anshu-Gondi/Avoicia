# FinTally Voice — Codebook Validation

- Schema version: 1
- Feature dimension: 32
- K-means seed: 252758545
- Feature and centroid storage: IEEE-754 FP32
- Validation distance arithmetic: FP64 accumulation over FP32 values
- Languages evaluated: 3

## Results

| Language | Backend | Seed idx | LBG splits | Train frames | Validation frames | Clusters | Occupied (validation) | Empty (validation) | Converged | Iterations | Training inertia | Validation SSE | Validation MSE | Validation RMSE/dimension | Max validation squared distance |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| en | cuda-nearest-assignment+rayon-reduction | 2 | 8 | 4628995 | 900152 | 128 | 128 | 0 | true | 162 | 4.41303148e7 | 8.51503666e6 | 9.45955423e0 | 5.43701269e-1 | 4.71399265e3 |
| fr | cuda-nearest-assignment+rayon-reduction | 0 | 8 | 740395 | 90550 | 128 | 128 | 0 | true | 526 | 6.88286416e6 | 7.73423775e5 | 8.54140006e0 | 5.16641802e-1 | 4.17436740e2 |
| hi | cuda-nearest-assignment+rayon-reduction | 2 | 8 | 2112345 | 900694 | 128 | 127 | 1 | true | 224 | 1.51847669e7 | 7.87253183e6 | 8.74051768e0 | 5.22629101e-1 | 6.72064109e2 |

## Diagnostics

- **hi**: 1 of 128 centroids had zero assignments on the validation split.

Note: training inertia is measured on the training split. Validation SSE is total validation squared error, and Validation MSE is the mean nearest-centroid squared distance per validation frame. RMSE/dimension is the square root of MSE divided by feature dimensionality.
Note: an empty validation cluster means no held-out validation frame selected that centroid; it does not, by itself, prove the centroid is dead on the training distribution.
