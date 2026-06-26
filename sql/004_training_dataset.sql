-- Training dataset: join interactions with user and item features
-- Uses CTE, JOIN, CASE WHEN, time-based split

WITH user_item_features AS (
    SELECT
        r.user_id,
        r.item_id,
        r.rating,
        r.timestamp,
        r.is_positive,
        uf.user_num_ratings,
        uf.user_avg_rating,
        uf.user_positive_rate,
        uf.user_last_timestamp,
        iff.item_num_ratings,
        iff.item_avg_rating,
        iff.item_positive_rate,
        iff.item_popularity_rank,
        iff.genre_count,
        iff.release_year
    FROM ratings r
    JOIN user_features uf ON r.user_id = uf.user_id
    JOIN item_features iff ON r.item_id = iff.item_id
),
time_split AS (
    SELECT *,
        CASE
            WHEN timestamp < (SELECT PERCENTILE_CONT(0.70) WITHIN GROUP (ORDER BY timestamp) FROM ratings)
                THEN 'train'
            WHEN timestamp < (SELECT PERCENTILE_CONT(0.85) WITHIN GROUP (ORDER BY timestamp) FROM ratings)
                THEN 'validation'
            ELSE 'test'
        END AS split
    FROM user_item_features
)
SELECT * FROM time_split ORDER BY user_id, timestamp;
