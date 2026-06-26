-- Create prediction_logs table for storing API recommendation requests
CREATE TABLE IF NOT EXISTS prediction_logs (
    request_id TEXT PRIMARY KEY,
    user_id INT,
    top_k INT,
    recommended_items TEXT,
    model_name TEXT,
    model_version TEXT,
    latency_ms FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Query to analyze prediction logs: top requested users
-- SELECT user_id, COUNT(*) AS request_count
-- FROM prediction_logs
-- GROUP BY user_id
-- ORDER BY request_count DESC
-- LIMIT 10;

-- Query to analyze average latency by model version
-- SELECT model_version, AVG(latency_ms) AS avg_latency, COUNT(*) AS total_requests
-- FROM prediction_logs
-- GROUP BY model_version
-- ORDER BY avg_latency;
