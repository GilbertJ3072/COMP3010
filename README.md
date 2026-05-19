# BLEVE Target Pressure Prediction

Machine learning pipeline for predicting blast pressure from BLEVE (Boiling Liquid Expanding Vapour Explosion) events, built for a Kaggle competition submission.

## Overview

The pipeline trains and ensembles four model types:
- Linear Regression (baseline)
- Gradient Boosted Decision Trees (XGBoost and LightGBM)
- Multilayer Perceptron (MLP)
- FT-Transformer (Feature Tokenizer + Transformer, Gorishniy et al. 2021)

Predictions from all models are combined via weighted ensembling, where weights are determined by each model's validation loss.

## Requirements

```bash
pip install numpy pandas scikit-learn matplotlib seaborn scipy xgboost lightgbm torch
```

## Data

Place the following files in the project root before running:
- `train.csv` — training data with labels
- `test.csv` — test data for prediction

Output predictions are written to `prediction.csv` in the format expected by Kaggle.

## Pipeline

### 1. Data Cleaning
- Fixes misspellings in the `Status` column
- Drops rows with null or infinite values from training data
- One-hot encodes categorical features
- Removes outliers using a Z-score threshold of 3.0

### 2. Feature Engineering
The following features are constructed from the raw data:
- Tank volume (width × length × height)
- Obstacle volume (width × height × thickness)
- Tank relative pressure (failure pressure − critical pressure)
- Relative critical vapour temperature (vapour temp − critical temp)
- Relative critical liquid temperature (liquid temp − critical temp)
- Vapour ratio (vapour height / tank height)
- Sensor distance (Euclidean distance from origin)
- Sensor to obstacle ratio (sensor distance / obstacle distance)

### 3. Preprocessing
- Log transform applied to target variable to normalise skewed distribution
- Standard scaling applied to all features (fit on training set only)
- 80/20 train/validation split

### 4. Data Augmentation
Gaussian noise scaled to 1% of each feature's standard deviation is added to the training data to inflate dataset size and act as a regulariser.

### 5. Models

#### Linear Regression
Baseline model. Poor performance expected due to non-linear relationships in the data.

#### XGBoost / LightGBM
Gradient boosted decision trees tuned via `RandomizedSearchCV` with 5-fold cross validation, optimising negative MAPE. Both models train on log-transformed targets and predictions are exponentiated before evaluation.

#### MLP
Four-layer perceptron with BatchNorm, LeakyReLU activations, and dropout. Hyperparameters tuned via grid search over:
- Learning rate: [1e-5, 1e-2]
- Weight decay: [1e-6, 1e-3]
- Number of layers: [2, 5]
- Hidden size: {128, 256}
- Loss criterion: MSE, MAPE, sMAPE

Training uses sMAPE as the evaluation criterion regardless of which criterion is used for training, ensuring fair cross-criterion comparison. Early stopping with patience 60.

#### FT-Transformer
Implementation of the FT-Transformer architecture from Gorishniy et al. (2021). Each input feature is individually embedded via a learned weight vector (Feature Tokenizer), then processed by a stack of Transformer layers with PreNorm, multi-head self-attention, and feedforward blocks. The final CLS token representation is used for prediction.

Hyperparameters tuned via grid search over:
- Token dimension (d_model): [64, 128, 192, 256, 512]
- Number of attention heads: [4, 8]
- Number of layers: [1, 5]
- Dropout: [0.0, 0.1, 0.3]
- Learning rate: [1e-4, 1e-3]
- Weight decay: [1e-5, 1e-4]

Best configuration found: `d_model=192, nhead=8, num_layers=3, dropout=0.0, lr=0.001` — matching the paper's own default configuration.

### 6. Ensembling
Each neural model type is trained across 5 random seeds. Final predictions are a weighted average across all models, where weights are inversely proportional to each model's validation sMAPE loss. This reduces variance from any single model's random initialisation.

## Notebook Structure

| Cell | Contents |
|------|----------|
| 1 | Imports |
| 2 | Export prediction function |
| 3 | Data loading and distribution plots |
| 4 | Data cleaning and outlier removal |
| 5 | Data augmentation |
| 6 | K-fold evaluation function |
| 7 | Log transform |
| 8 | Feature engineering and permutation importance |
| 9 | Scaling |
| 10 | Final data loading |
| 11 | Linear regression |
| 12 | LightGBM tuning |
| 13 | XGBoost tuning |
| 14 | MLP definition, loss functions, tuning |
| 15 | MLP ensemble training |
| 16 | FT-Transformer definition |
| 17 | FT-Transformer tuning |
| 18 | FT-Transformer ensemble training |
| 19 | Final ensembled prediction export |

## Reference

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. *NeurIPS 2021*. https://github.com/yandex-research/rtdl
