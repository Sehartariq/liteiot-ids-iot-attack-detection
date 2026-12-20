# LiteIoT IDS results

## 2 classes (test set)

| model                          |   accuracy |   macro_f1 |     size_kb |   latency_ms |
|:-------------------------------|-----------:|-----------:|------------:|-------------:|
| Teacher (LightGBM)             |     0.9702 |     0.7994 |   1373.6562 |       2.3261 |
| LightGBM                       |     0.9698 |     0.7987 |    677.6182 |       2.1857 |
| XGBoost                        |     0.9701 |     0.7973 |   1035.0947 |       1.0840 |
| Random Forest                  |     0.9696 |     0.7817 | 133450.8594 |      44.9907 |
| LiteIoT student (float32)      |     0.9657 |     0.7724 |      7.0078 |       0.2906 |
| LiteIoT student (int8, router) |     0.9657 |     0.7710 |      2.3594 |       0.2906 |
| 1D-CNN                         |     0.9667 |     0.7635 |     39.1328 |       0.9044 |
| MLP                            |     0.9663 |     0.7548 |    136.7656 |       0.1932 |
| KNN                            |     0.9631 |     0.7534 |  14205.0312 |      12.4662 |
| Decision Tree                  |     0.9571 |     0.7416 |    725.7139 |       0.1624 |
| Logistic Regression            |     0.9590 |     0.6361 |      0.8594 |       0.1171 |
| Naive Bayes                    |     0.8473 |     0.6314 |      1.2246 |       0.1481 |

### Ablation, 2 classes

| variant                                                              |   level |   accuracy |   macro_f1 |   weighted_f1 |   params |
|:---------------------------------------------------------------------|--------:|-----------:|-----------:|--------------:|---------:|
| Full LiteIoT (feature selection + distillation + rare-class weights) |       2 |     0.9657 |     0.7724 |        0.9644 |     1794 |
| No distillation (labels only)                                        |       2 |     0.9626 |     0.7925 |        0.9645 |     1794 |
| No rare-class weights                                                |       2 |     0.9668 |     0.7542 |        0.9634 |     1794 |
| No distillation, no rare-class weights (plain tiny network)          |       2 |     0.9649 |     0.7665 |        0.9635 |     1794 |
| All 39 features (no feature selection)                               |       2 |     0.9662 |     0.7856 |        0.9657 |     2402 |

## 8 classes (test set)

| model                          |   accuracy |   macro_f1 |     size_kb |   latency_ms |
|:-------------------------------|-----------:|-----------:|------------:|-------------:|
| Teacher (LightGBM)             |     0.8516 |     0.6937 |   8488.5615 |       3.0831 |
| XGBoost                        |     0.8508 |     0.6898 |   6631.3486 |       8.0391 |
| LightGBM                       |     0.8508 |     0.6887 |   5421.1084 |       3.2793 |
| Random Forest                  |     0.8389 |     0.6738 | 996514.4375 |     158.2492 |
| MLP                            |     0.8398 |     0.6600 |    142.7773 |       0.4480 |
| LiteIoT student (float32)      |     0.8323 |     0.6571 |      7.7812 |       0.3612 |
| 1D-CNN                         |     0.8348 |     0.6524 |     40.6562 |       0.8168 |
| LiteIoT student (int8, router) |     0.8286 |     0.6508 |      2.5938 |       0.3612 |
| Decision Tree                  |     0.8095 |     0.6285 |   6182.7764 |       0.3666 |
| KNN                            |     0.8119 |     0.6224 |  14205.0781 |      31.7975 |
| Logistic Regression            |     0.7787 |     0.5619 |      2.0576 |       0.4870 |
| Naive Bayes                    |     0.6068 |     0.4020 |      3.2402 |       0.6672 |

### Ablation, 8 classes

| variant                                                              |   level |   accuracy |   macro_f1 |   weighted_f1 |   params |
|:---------------------------------------------------------------------|--------:|-----------:|-----------:|--------------:|---------:|
| Full LiteIoT (feature selection + distillation + rare-class weights) |       8 |     0.8325 |     0.6576 |        0.8262 |     1992 |
| No distillation (labels only)                                        |       8 |     0.8261 |     0.6618 |        0.8314 |     1992 |
| No rare-class weights                                                |       8 |     0.8319 |     0.6427 |        0.8281 |     1992 |
| No distillation, no rare-class weights (plain tiny network)          |       8 |     0.8386 |     0.6559 |        0.8350 |     1992 |
| All 39 features (no feature selection)                               |       8 |     0.8369 |     0.6651 |        0.8310 |     2600 |

## 34 classes (test set)

| model                          |   accuracy |   macro_f1 |      size_kb |   latency_ms |
|:-------------------------------|-----------:|-----------:|-------------:|-------------:|
| XGBoost                        |     0.7528 |     0.6035 |   23085.6787 |       7.9810 |
| Teacher (LightGBM)             |     0.7519 |     0.5983 |   19635.4082 |       3.9725 |
| Random Forest                  |     0.7399 |     0.5943 | 3922965.0645 |     220.0835 |
| MLP                            |     0.7359 |     0.5757 |     162.9316 |       0.1814 |
| Decision Tree                  |     0.7019 |     0.5583 |   24681.2637 |       0.1396 |
| 1D-CNN                         |     0.7187 |     0.5572 |      47.2578 |       0.3108 |
| KNN                            |     0.6978 |     0.5558 |   14205.2451 |      12.3560 |
| LiteIoT student (float32)      |     0.6943 |     0.5449 |      11.1328 |       0.1978 |
| LiteIoT student (int8, router) |     0.6825 |     0.5347 |       3.6094 |       0.1978 |
| Logistic Regression            |     0.6702 |     0.5005 |       6.5566 |       0.1077 |
| Naive Bayes                    |     0.5694 |     0.4122 |      11.9512 |       0.8865 |
| LightGBM                       |     0.2319 |     0.1150 |   10825.3965 |       3.4568 |

### Ablation, 34 classes

| variant                                                              |   level |   accuracy |   macro_f1 |   weighted_f1 |   params |
|:---------------------------------------------------------------------|--------:|-----------:|-----------:|--------------:|---------:|
| Full LiteIoT (feature selection + distillation + rare-class weights) |      34 |     0.7089 |     0.5660 |        0.7013 |     2850 |
| No distillation (labels only)                                        |      34 |     0.6902 |     0.5526 |        0.6947 |     2850 |
| No rare-class weights                                                |      34 |     0.7119 |     0.5381 |        0.7002 |     2850 |
| No distillation, no rare-class weights (plain tiny network)          |      34 |     0.7215 |     0.5503 |        0.7111 |     2850 |
| All 39 features (no feature selection)                               |      34 |     0.7241 |     0.5944 |        0.7162 |     3458 |
