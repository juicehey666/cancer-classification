# Dataset A 5-Fold 分组划分核查表（`splits_5fold.csv`）

- **总样本数**：637（良性 499，恶性 138）
- **总独立组数**：625（含 11 组重复/疑似同源图像，共 23 张，全部强制隔离在同一折内）
- **分组验证口径**：按重复或疑似同源图像分组验证（缺少患者 ID，患者级独立性仍待确认）
- **稀有分辨率合并**：`640x480` (15)、`1280x876` (11)、`1618x1216` (9)、`1200x932` (4)、`1264x880` (4) 共 43 张合并为 `other_res` 桶

## 1. 各折样本与分辨率桶分布

| Fold | 总数 | 良性(0) | 恶性(1) | 恶性占比 | 组数 | 768×576 (B/M) | 1552×873 (B/M) | 1024×768 (B/M) | 1260×910 (B/M) | other_res (B/M) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 0 | 128 | 100 | **28** | 21.9% | 126 | 62/13 | 12/6 | 13/5 | 7/1 | 6/3 |
| Fold 1 | 127 | 100 | **27** | 21.3% | 124 | 63/13 | 12/7 | 12/3 | 8/1 | 5/3 |
| Fold 2 | 127 | 100 | **27** | 21.3% | 124 | 62/13 | 13/7 | 12/3 | 7/1 | 6/3 |
| Fold 3 | 128 | 100 | **28** | 21.9% | 126 | 61/14 | 14/6 | 14/3 | 6/2 | 5/3 |
| Fold 4 | 127 | 99 | **28** | 22.0% | 125 | 62/14 | 12/5 | 14/3 | 6/2 | 5/4 |

## 2. 已隔离的 11 组重复 / 疑似同源图像明细

| Group ID | 类型 | 类别 | 分配折 | 图像列表 |
| :---: | :--- | :---: | :---: | :--- |
| `G000` | `exact_rgb` | 良性(0) | Fold 0 | benign (100).Jpg, benign (101).Jpg, benign (102).Jpg |
| `G001` | `exact_rgb` | 恶性(1) | Fold 3 | malignant (53).Jpg, malignant (54).Jpg |
| `G002` | `exact_rgb` | 恶性(1) | Fold 2 | malignant (71).Jpg, malignant (72).Jpg |
| `G003` | `exact_rgb` | 恶性(1) | Fold 1 | malignant (98).Jpg, malignant (111).Jpg |
| `G004` | `near_dup_identical_fov` | 良性(0) | Fold 1 | benign (304).Jpg, benign (305).Jpg |
| `G005` | `near_dup_identical_fov` | 良性(0) | Fold 3 | benign (350).Jpg, benign (418).Jpg |
| `G006` | `near_dup_identical_fov` | 良性(0) | Fold 2 | benign (351).Jpg, benign (417).Jpg |
| `G007` | `near_dup_identical_fov` | 良性(0) | Fold 1 | benign (352).Jpg, benign (423).Jpg |
| `G008` | `near_dup_identical_fov` | 良性(0) | Fold 2 | benign (222).Jpg, benign (563).Jpg |
| `G009` | `suspected_homologous` | 恶性(1) | Fold 4 | malignant (128).Jpg, malignant (129).Jpg |
| `G010` | `suspected_homologous` | 良性(0) | Fold 4 | benign (91).Jpg, benign (92).Jpg |
