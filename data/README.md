# Data Directory

## Structure

```
data/
├── raw/          # Original MovieLens dataset files
│   └── ml-100k/  # MovieLens 100K (after download)
├── processed/    # Processed training datasets
│   ├── training_dataset.parquet
│   └── candidates.parquet
└── README.md
```

## Dataset: MovieLens 100K

- Source: https://grouplens.org/datasets/movielens/100k/
- 100,000 ratings (1-5) from 943 users on 1,682 movies
- Each user has rated at least 20 movies
- Simple demographic info for users (age, gender, occupation, zip)

## Data Files (raw/ml-100k/)

| File | Description |
|------|-------------|
| u.data | Full dataset of 100,000 ratings (tab-separated) |
| u.item | Movie information |
| u.user | User demographic information |
| u.genre | Genre list |
| u.occupation | Occupation list |
