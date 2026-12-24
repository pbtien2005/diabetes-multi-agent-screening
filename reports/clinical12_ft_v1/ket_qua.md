# Kết quả FT-Transformer (clinical12)

Mô hình `clinical12_ft_v1_transformer`: FT-Transformer d=64, 3 block, 4 head, 15 epoch cố định, lr 0.0003. Ngưỡng gắn cờ 0.5231, hiệu chỉnh sigmoid từ OOF 2025 của train.

## So sánh trên OOF 2025 (3-fold theo bang trong train)

Cùng dữ liệu, cùng fold và cùng quy tắc chọn ngưỡng (precision cao nhất với recall ≥ 80%) như các họ mô hình khác trong nested_v1. Đây chưa phải ước lượng nested 5×3.

| Mô hình | Recall | Precision | AP |
|---|---:|---:|---:|
| lr_c0.1 | 80.01% | 29.78% | 0.4038 |
| lr_c1 | 80.00% | 29.79% | 0.4038 |
| hgb_l31 | 80.01% | 30.28% | 0.4196 |
| hgb_l63 | 80.00% | 30.26% | 0.4197 |
| catboost_d4 | 80.01% | 30.32% | 0.4206 |
| catboost_d6 | 80.00% | 30.37% | 0.4214 |
| mlp_64_32 | 80.00% | 30.22% | 0.4187 |
| mlp_128_64 | 80.00% | 30.26% | 0.4187 |
| **ft_d64_l3 (FT-Transformer)** | 80.00% | 30.24% | 0.4202 |

## Mốc mô tả trên các bang validation và test (đã dùng nhiều lần)

### validation

| Mô hình | Recall | Precision | AP | Brier |
|---|---:|---:|---:|---:|
| CatBoost d6 | 80.37% | 31.46% | 0.4327 | 0.1047 |
| MLP 128-64 | 79.86% | 31.71% | 0.4311 | 0.1050 |
| **FT-Transformer** | 80.57% | 31.47% | 0.4320 | 0.1047 |

Nhóm 18–44 tuổi: FT-Transformer recall 48.38%, precision 21.41%; CatBoost d6 recall 50.36%, precision 21.48%.

### test

| Mô hình | Recall | Precision | AP | Brier |
|---|---:|---:|---:|---:|
| CatBoost d6 | 77.23% | 29.26% | 0.3994 | 0.0950 |
| MLP 128-64 | 76.92% | 29.56% | 0.3981 | 0.0951 |
| **FT-Transformer** | 77.50% | 29.35% | 0.3999 | 0.0950 |

Nhóm 18–44 tuổi: FT-Transformer recall 43.80%, precision 19.98%; CatBoost d6 recall 44.65%, precision 19.34%.

## Giới hạn

- One seed, one geographic split; no nested outer estimate for this model.
- Validation and test jurisdictions were reused in earlier project experiments.
- Scores are unweighted on survey respondents of a self-reported label.
