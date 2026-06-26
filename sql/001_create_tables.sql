DROP TABLE IF EXISTS prediction_logs CASCADE;
DROP TABLE IF EXISTS item_features CASCADE;
DROP TABLE IF EXISTS user_features CASCADE;
DROP TABLE IF EXISTS ratings CASCADE;
DROP TABLE IF EXISTS movies CASCADE;
DROP TABLE IF EXISTS users CASCADE;

CREATE TABLE users (
    user_id INT PRIMARY KEY,
    gender TEXT,
    age INT,
    occupation TEXT,
    zip_code TEXT
);

CREATE TABLE movies (
    item_id INT PRIMARY KEY,
    title TEXT,
    genres TEXT,
    release_year INT
);

CREATE TABLE ratings (
    user_id INT,
    item_id INT,
    rating FLOAT,
    timestamp BIGINT,
    is_positive INT,
    PRIMARY KEY (user_id, item_id, timestamp)
);

CREATE TABLE user_features (
    user_id INT PRIMARY KEY,
    user_num_ratings INT,
    user_avg_rating FLOAT,
    user_positive_rate FLOAT,
    user_last_timestamp BIGINT
);

CREATE TABLE item_features (
    item_id INT PRIMARY KEY,
    item_num_ratings INT,
    item_avg_rating FLOAT,
    item_positive_rate FLOAT,
    item_popularity_rank INT,
    genre_count INT,
    release_year INT
);

CREATE TABLE prediction_logs (
    request_id TEXT PRIMARY KEY,
    user_id INT,
    top_k INT,
    recommended_items TEXT,
    model_name TEXT,
    model_version TEXT,
    latency_ms FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
