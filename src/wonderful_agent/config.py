from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Optional so `--dry-run` can validate/transform data without secrets
    # configured yet; cli.main() enforces these are set before a real run.
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4.1-mini"
    frontend_origin: str = "http://localhost:3000"

    pinecone_api_key: str | None = None
    pinecone_index_name: str = "healthcare-kb"
    pinecone_namespace: str = "doctors"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    data_source_path: str = "data/healthcare_data_v2.json"
    generation_root: str = "data/generations"
    embedding_batch_size: int = 100
    upsert_batch_size: int = 100
    log_level: str = "INFO"
