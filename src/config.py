from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        protected_namespaces=("settings_",),
    )

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "reco_rank"
    postgres_user: str = "reco_user"
    postgres_password: str = "reco_password"
    mlflow_tracking_uri: str = "http://localhost:5000"
    model_path: str = "artifacts/models/best_ranker.pkl"
    model_version: str = "v1"

    @property
    def database_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
