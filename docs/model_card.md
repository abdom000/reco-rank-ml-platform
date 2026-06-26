# Model Card: RecoRank ML Platform

## Model Name
CatBoostRanker (or best performing model variant)

## Training Data
- **Dataset**: MovieLens 100K
- **Source**: GroupLens Research (grouplens.org/datasets/movielens/100k/)
- **Size**: 100,000 ratings from 943 users on 1,682 movies
- **Time period**: Not specified; sorted by timestamp for temporal split

## Target Definition
- **`is_positive`**: 1 if rating >= 4, else 0
- **Task**: Binary classification (will user like this movie?)

## Features

### User Features (from SQL)
- `user_num_ratings`: Total ratings by user
- `user_avg_rating`: Average rating given by user
- `user_positive_rate`: Fraction of positive ratings by user
- `user_last_timestamp`: Most recent rating timestamp

### Item Features (from SQL)
- `item_num_ratings`: Total ratings received
- `item_avg_rating`: Average rating received
- `item_positive_rate`: Fraction of positive ratings received
- `item_popularity_rank`: Rank by number of ratings (window function)
- `genre_count`: Number of genres for the movie
- `release_year`: Year the movie was released

### Interaction Features (from Python)
- `rating_diff`: user_avg_rating - item_avg_rating
- `score_rank_ratio`: candidate_score / (popularity_rank + 1)

## Validation Strategy
- **Time-based split** (temporal): 70% train, 15% validation, 15% test
- Ratings sorted by timestamp, not randomly shuffled
- Why temporal split is better for recommender systems:
  - Simulates real-world deployment where you predict future interactions
  - Avoids optimistic bias from using future data to predict past
  - More realistic estimate of how the model will perform in production

## Metrics

### Classification Metrics
- ROC-AUC, Log Loss, F1, Precision, Recall, Accuracy

### Ranking Metrics (at K=5, 10, 20)
- Precision@K, Recall@K, NDCG@K, MAP@K, HitRate@K, Coverage@K

## Limitations
1. **Cold-start users**: Users with few ratings have unreliable features
2. **Cold-start items**: New items with no rating history can't be recommended
3. **Popularity bias**: Model may favor popular items over niche items
4. **Static dataset**: Model doesn't update with new user interactions
5. **No user context**: Time of day, device, location not considered

## Ethical Considerations
- Model may perpetuate popularity bias, limiting exposure of lesser-known items
- User demographic features (gender, age, occupation) stored but not used in current model
- No explicit feedback (likes/dislikes) - inferred from rating thresholds

## Recommended Use
- Movie recommendation services
- Ranking candidate items by predicted user preference
- Educational demonstration of recommendation system pipeline

## Not Recommended Use
- High-stakes recommendation decisions
- Real-time systems without periodic model retraining
- Applications requiring explanation of recommendations
