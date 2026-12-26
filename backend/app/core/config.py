import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BACKEND_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH)


class Settings:
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql://postgres:YOUR_PASSWORD@localhost:5432/visionflow",
    )
    MODEL_NAME: str = os.getenv("MODEL_NAME", "yolo11n.pt")
    POSE_MODEL_NAME: str = os.getenv("POSE_MODEL_NAME", "yolo11n-pose.pt")
    SAMPLE_FPS: float = float(os.getenv("SAMPLE_FPS", "10.0"))
    CONF_THRESHOLD: float = float(os.getenv("CONF_THRESHOLD", "0.35"))
    POSE_CONF_THRESHOLD: float = float(os.getenv("POSE_CONF_THRESHOLD", "0.30"))
    MIN_TRACK_FRAMES: int = int(os.getenv("MIN_TRACK_FRAMES", "5"))

    STORAGE_DIR: Path = BACKEND_DIR / "storage"
    VIDEOS_DIR: Path = STORAGE_DIR / "videos"
    THUMBNAILS_DIR: Path = STORAGE_DIR / "thumbnails"
    EVIDENCE_DIR: Path = STORAGE_DIR / "evidence"
    EVENT_GAP_THRESHOLD_MS: int = int(os.getenv("EVENT_GAP_THRESHOLD_MS", "8000"))
    ANOMALY_UNATTENDED_DURATION_MS: int = int(os.getenv("ANOMALY_UNATTENDED_DURATION_MS", "30000"))
    ANOMALY_UNATTENDED_CONF_THRESHOLD: float = float(os.getenv("ANOMALY_UNATTENDED_CONF_THRESHOLD", "0.30"))
    ANOMALY_RESTRICTED_ENTRY_CONF_THRESHOLD: float = float(os.getenv("ANOMALY_RESTRICTED_ENTRY_CONF_THRESHOLD", "0.35"))
    ANOMALY_PRIORITY_EVIDENCE_WEIGHT: float = float(os.getenv("ANOMALY_PRIORITY_EVIDENCE_WEIGHT", "0.4"))
    ANOMALY_PRIORITY_CONF_WEIGHT: float = float(os.getenv("ANOMALY_PRIORITY_CONF_WEIGHT", "0.4"))
    ANOMALY_PRIORITY_TRACK_WEIGHT: float = float(os.getenv("ANOMALY_PRIORITY_TRACK_WEIGHT", "0.2"))

    # Stage 2 VLM verification (LM Studio OpenAI-compatible server)
    VLM_ENABLED: bool = os.getenv("VLM_ENABLED", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    _raw_vlm_url: str = os.getenv("VLM_BASE_URL", "http://localhost:1234/v1").strip().rstrip("/")
    VLM_BASE_URL: str = (
        _raw_vlm_url if _raw_vlm_url.endswith("/v1") else f"{_raw_vlm_url}/v1"
    )
    VLM_MODEL: str = os.getenv("VLM_MODEL", "qwen2.5-vl-3b-instruct")
    VLM_TIMEOUT_SECONDS: int = int(os.getenv("VLM_TIMEOUT_SECONDS", "90"))

    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ]

    def ensure_directories(self) -> None:
        self.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        self.THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
        self.EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
