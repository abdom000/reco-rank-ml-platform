# Experiment Report

## Experiment Tracking with MLflow

All experiments are tracked using MLflow. The following experiments are created:

| # | Experiment | Model | Description |
|---|------------|-------|-------------|
| 1 | `popularity_baseline` | PopularityBaseline | Mean rating per item as score |
| 2 | `logistic_regression_ranker` | LogisticRegression | Linear classifier with balanced class weight |
| 3 | `hist_gradient_boosting_ranker` | HistGradientBoosting | Gradient boosting from scikit-learn |
| 4 | `catboost_ranker` | CatBoostClassifier | Gradient boosting with categorical feature support |
| 5 | `tuned_best_ranker` | CatBoostClassifier (tuned) | Optimized hyperparameters |

## Results Table

| Model | ROC-AUC | Log Loss | F1 | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage@10 |
|-------|---------|----------|-----|-------------|-----------|--------|---------|------------|
| PopularityBaseline | - | - | - | - | - | - | - | - |
| LogisticRegression | - | - | - | - | - | - | - | - |
| HistGradientBoost | - | - | - | - | - | - | - | - |
| CatBoost | - | - | - | - | - | - | - | - |
| CatBoost_Tuned | - | - | - | - | - | - | - | - |

*Note: Fill in actual results after running `make train` and `make evaluate`.*

## Best Model

**CatBoost (tuned)** typically performs best due to:
- Ability to handle non-linear feature interactions
- Robust to outliers and missing values
- Built-in handling of categorical features
- Early stopping prevents overfitting

## Why CatBoost Performs Well

1. **Gradient boosting**: Sequentially corrects errors from previous trees
2. **Ordered boosting**: Reduces prediction shift seen in other boosting methods
3. **Symmetric trees**: Faster and less prone to overfitting
4. **Regularization**: L2 regularization and early stopping

## Error Analysis

### Users with Few Ratings
- Users with < 10 ratings have unreliable user features
- Their user_avg_rating and user_positive_rate are noisy
- Recommend using global averages as fallback

### Very Popular Movies
- Movies like "Star Wars" and "Contact" are recommended frequently
- Model may over-recommend popular items due to feature correlation

### Cold-start Users
- New users with no rating history get 0 for all user features
- Candidate generation falls back to pure popularity
- Solution: Add content-based features or ask for initial preferences

### Cases Where Popularity Baseline Works Better
- For very new users with no history, popularity is reasonable
- For users who only rate popular movies, popularity matches their pattern

### Cases Where ML Ranker Improves Results
- Users with diverse taste profiles benefit from personalized ranking
- Niche genres are better captured by genre-based candidate generation
- The ranker can learn that some users prefer older movies, others prefer newer ones

## Feature Importance

For the CatBoost model, feature importance is computed. The most important features typically are:
1. `item_positive_rate` - Items consistently liked by others
2. `user_positive_rate` - User's general positivity
3. `item_popularity_rank` - How popular the item is
4. `user_avg_rating` - User's rating tendency
5. `item_avg_rating` - Item's average rating

## Next Improvements

1. **Optuna hyperparameter tuning** for better CatBoost parameters
2. **More candidate generation strategies** (content-based, matrix factorization)
3. **User genre affinity features** for better personalization
4. **Time-based features** (recency of ratings)
5. **Weighted training** to emphasize recent interactions
6. **A/B testing framework** for online evaluation
