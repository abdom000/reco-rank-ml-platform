-- User features: compute aggregate statistics per user from rating history
-- Uses GROUP BY, COUNT, AVG, CASE WHEN, MAX

INSERT INTO user_features (user_id, user_num_ratings, user_avg_rating, user_positive_rate, user_last_timestamp)
SELECT
    r.user_id,
    COUNT(*) AS user_num_ratings,
    AVG(r.rating) AS user_avg_rating,
    AVG(CASE WHEN r.rating >= 4 THEN 1.0 ELSE 0.0 END) AS user_positive_rate,
    MAX(r.timestamp) AS user_last_timestamp
FROM ratings r
GROUP BY r.user_id
ON CONFLICT (user_id) DO UPDATE SET
    user_num_ratings = EXCLUDED.user_num_ratings,
    user_avg_rating = EXCLUDED.user_avg_rating,
    user_positive_rate = EXCLUDED.user_positive_rate,
    user_last_timestamp = EXCLUDED.user_last_timestamp;
