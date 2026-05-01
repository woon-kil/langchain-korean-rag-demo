"""환경 변수 + 공통 설정.

모든 모듈은 이 파일에서 설정을 가져온다. .env 변경 시 한 곳만 수정.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 프로젝트 루트 = 이 파일의 두 단계 위
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ----- PostgreSQL -----
PG_DSN: str = os.getenv(
    "PG_DSN",
    "postgresql://ragdemo:ragdemo@localhost:5433/rag_demo",
)

# ----- Ollama -----
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "bge-m3")
GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "qwen3:32b")

# ----- Reranker -----
RERANKER_URL: str | None = os.getenv("RERANKER_URL") or None

# ----- 데이터 경로 -----
CORPUS_DIR: Path = PROJECT_ROOT / "data" / "corpus"
MANIFEST_PATH: Path = PROJECT_ROOT / "data" / "corpus_manifest.json"
EVAL_DATASET_PATH: Path = PROJECT_ROOT / "data" / "eval_dataset.json"
EVAL_RESULTS_DIR: Path = PROJECT_ROOT / "evaluate" / "results"

# ----- 임베딩 차원 (bge-m3 = 1024) -----
EMBEDDING_DIM: int = 1024

# ----- 청킹 파라미터 -----
# 한국어 그룹웨어 문서 기준으로 튜닝.
# 면접 시 "왜 이 값이냐?"는 질문에 답하기 위해 명시적 상수로.
CHUNK_MIN_CHARS: int = 200      # 이보다 작으면 다음 섹션과 병합
CHUNK_MAX_CHARS: int = 1500     # 이보다 크면 문단 단위로 재분할
CHUNK_OVERLAP_CHARS: int = 100  # 긴 청크 재분할 시 오버랩

# ----- RAGAS 평가 -----
RAGAS_LLM: str = os.getenv("RAGAS_LLM", "ollama:qwen3:32b")
RAGAS_EMBEDDINGS: str = os.getenv("RAGAS_EMBEDDINGS", "ollama:bge-m3")
