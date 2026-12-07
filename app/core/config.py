from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    app_name: str = "MAIM Knowledge Assistant"
    app_version: str = "0.1.0"

    apinex_api_key: str = ""
    apinex_base_url: str = "https://api.apinex.bond/v1"
    apinex_model: str = ""
    database_url: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()