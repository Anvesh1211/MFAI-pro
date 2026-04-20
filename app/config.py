import os
from dotenv import load_dotenv

load_dotenv()

# FastAPI Config
DEBUG = os.getenv("DEBUG", "True") == "True"
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")

# CORS - Allow all for development, restrict in production
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "https://localhost",
    FRONTEND_URL,
]

# Add wildcard for development
if DEBUG:
    ALLOWED_ORIGINS.append("*")

# File Upload
UPLOAD_DIR = "./uploads"
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50MB

# ML Config
DEFAULT_K_RANGE = (2, 10)
DEFAULT_RANDOM_STATE = 42
