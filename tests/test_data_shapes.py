import pytest
import pandas as pd


class TestModelMetadata:
    def test_model_metadata_loads_correctly(self):
        import json
        from src.utils.paths import ARTIFACTS_MODELS

        meta_path = ARTIFACTS_MODELS / "model_metadata.json"
        if not meta_path.exists():
            pytest.skip("Model metadata not found. Train a model first.")

        with open(meta_path) as f:
            metadata = json.load(f)

        assert "model_name" in metadata
        assert "model_version" in metadata
        assert "trained_at" in metadata
        assert "metrics" in metadata
        assert "roc_auc" in metadata["metrics"]
        assert "precision_at_10" in metadata["metrics"]
        assert "ndcg_at_10" in metadata["metrics"]
        assert isinstance(metadata["metrics"]["roc_auc"], (int, float))


class TestTrainingDataset:
    def test_training_dataset_has_target(self):
        from src.utils.paths import DATA_PROCESSED

        path = DATA_PROCESSED / "training_dataset.parquet"
        if not path.exists():
            pytest.skip("Training dataset not found. Run build_dataset.py first.")

        df = pd.read_parquet(path)
        assert "is_positive" in df.columns
        assert "split" in df.columns
        assert df["is_positive"].isin([0, 1]).all()

    def test_training_dataset_has_splits(self):
        from src.utils.paths import DATA_PROCESSED

        path = DATA_PROCESSED / "training_dataset.parquet"
        if not path.exists():
            pytest.skip("Training dataset not found.")

        df = pd.read_parquet(path)
        expected_splits = {"train", "validation", "test"}
        assert expected_splits.issubset(set(df["split"].unique()))
