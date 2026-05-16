from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Universe
    assets: tuple[str, ...] = Field(default=("SPY", "QQQ"))
    context_symbols: tuple[str, ...] = Field(
        default=("^VIX", "^VIX3M", "^VIX9D", "^VVIX"),
        description="Market-wide regime symbols (VIX term structure)",
    )

    # Portfolio
    initial_capital: float = Field(default=100_000.0)
    transaction_cost_bps: float = Field(default=10.0)
    max_drawdown_truncation: float = Field(default=0.50, description="Truncate training episode if DD exceeds this")

    # Date ranges
    train_start: str = Field(default="2005-01-01")
    train_end: str = Field(default="2022-12-31")
    val_start: str = Field(default="2023-01-01")
    val_end: str = Field(default="2023-12-31")
    test_start: str = Field(default="2024-01-01")
    test_end: str = Field(default="2026-05-01")

    # Directories
    data_dir: str = Field(default="data")
    models_dir: str = Field(default="models")
    results_dir: str = Field(default="results")
    logs_dir: str = Field(default="logs")
    signals_dir: str = Field(default="data/signals")

    @property
    def stocks_db_path(self) -> str:
        return str(Path(self.data_dir) / "stocks.db")

    @property
    def transaction_cost(self) -> float:
        return self.transaction_cost_bps / 10_000.0

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    @property
    def n_weights(self) -> int:
        """Weights vector includes cash."""
        return len(self.assets) + 1

    def ensure_dirs(self) -> None:
        for d in [
            self.data_dir,
            self.models_dir,
            self.results_dir,
            self.logs_dir,
            self.signals_dir,
            str(Path(self.models_dir) / "best"),
            str(Path(self.models_dir) / "checkpoints"),
        ]:
            Path(d).mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings
