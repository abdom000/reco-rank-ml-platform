-- Item features: compute aggregate statistics per item
-- Uses COUNT, AVG, CASE WHEN, window function (ROW_NUMBER)

WITH item_stats AS (
    SELECT
        r.item_id,
        COUNT(*) AS item_num_ratings,
        AVG(r.rating) AS item_avg_rating,
        AVG(CASE WHEN r.rating >= 4 THEN 1.0 ELSE 0.0 END) AS item_positive_rate,
        STRING_TO_ARRAY(m.genres, '|') AS genre_list,
        m.release_year
    FROM ratings r
    JOIN movies m ON r.item_id = m.item_id
    GROUP BY r.item_id, m.genres, m.release_year
)
INSERT INTO item_features (item_id, item_num_ratings, item_avg_rating, item_positive_rate, item_popularity_rank, genre_count, release_year)
SELECT
    item_id,
    item_num_ratings,
    item_avg_rating,
    item_positive_rate,
    ROW_NUMBER() OVER (ORDER BY item_num_ratings DESC) AS item_popularity_rank,
    COALESCE(ARRAY_LENGTH(genre_list, 1), 0) AS genre_count,
    COALESCE(release_year, 0) AS release_year
FROM item_stats
ON CONFLICT (item_id) DO UPDATE SET
    item_num_ratings = EXCLUDED.item_num_ratings,
    item_avg_rating = EXCLUDED.item_avg_rating,
    item_positive_rate = EXCLUDED.item_positive_rate,
    item_popularity_rank = EXCLUDED.item_popularity_rank,
    genre_count = EXCLUDED.genre_count,
    release_year = EXCLUDED.release_year;
