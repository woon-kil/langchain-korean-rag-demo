# 셋업 가이드 (D-4 압축 버전)

이 문서는 README의 "빠른 시작"을 처음 따라할 때 막히기 쉬운 부분을 다룹니다.

---

## 1. uv 설치 (없을 시)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# 또는 brew install uv
```

설치 확인:
```bash
uv --version  # uv 0.5.x 이상 권장
```

---

## 2. Python 가상환경 + 의존성 설치

```bash
cd ~/projects/langchain-korean-rag-demo

# uv가 자동으로 .venv 생성 + Python 3.11 다운로드 + 의존성 설치
uv sync

# 확인
uv run python --version  # Python 3.11.x
```

> **참고**: 첫 실행 시 `psycopg`, `kiwipiepy`, `ragas` 등 빌드되어 시간 걸림 (M4 Max에서 1~2분)

---

## 3. PostgreSQL + pgvector 기동

```bash
docker compose up -d postgres

# 헬스체크 통과 확인
docker compose ps
# 출력에 (healthy) 표시되어야 함

# 스키마 확인
docker compose exec postgres psql -U ragdemo -d rag_demo -c "\dt"
# doc_chunks 테이블 보여야 함
```

문제 시:
```bash
docker compose logs postgres
docker compose down -v && docker compose up -d postgres   # 완전 초기화
```

---

## 4. Ollama 모델 다운로드

```bash
# 호스트에서 실행 (Docker 안 아님)
ollama serve  # 별도 터미널에서

# 다른 터미널에서
ollama pull bge-m3        # 임베딩 (~1.2GB)
ollama pull qwen3:32b     # 생성 모델 (~20GB) — M4 Max 48GB OK

# 확인
ollama list
curl http://localhost:11434/api/tags | jq
```

---

## 5. 환경 변수 설정

```bash
cp .env.example .env

# 최소 수정 항목
# - PG_DSN: docker-compose 기본값 그대로 OK
# - OLLAMA_BASE_URL: localhost:11434 그대로 OK
# - RAGAS_LLM: 옵션 A(OpenAI) vs B(로컬) 선택
```

### RAGAS 평가 LLM 선택

**옵션 A: OpenAI (강력 권장, 비용 1~2$ 수준)**
```bash
# .env
OPENAI_API_KEY=sk-...
RAGAS_LLM=openai:gpt-4o-mini
RAGAS_EMBEDDINGS=openai:text-embedding-3-small
```
이유: RAGAS 평가는 LLM-as-Judge라 평가자 LLM이 약하면 점수가 노이즈. 데모 신뢰도를 위해 OpenAI 사용 권장.

**옵션 B: 로컬 Ollama (비용 0)**
```bash
# .env
RAGAS_LLM=ollama:qwen3:32b
RAGAS_EMBEDDINGS=ollama:bge-m3
```
README "한계 및 다음 스텝" 섹션에 솔직하게 명시: "로컬 LLM 평가의 노이즈 한계 인식".

---

## 6. 첫 실행 점검 (smoke test)

아직 ingest.py / chain.py가 없으니 의존성만 확인:

```bash
uv run python -c "
import langchain
import langchain_ollama
import langchain_postgres
import psycopg
from rank_bm25 import BM25Okapi
from kiwipiepy import Kiwi
import ragas
print('✓ 모든 의존성 정상 임포트')
print(f'  langchain: {langchain.__version__}')
"
```

```bash
# Ollama 헬스체크
uv run python -c "
import httpx
r = httpx.get('http://localhost:11434/api/tags')
print('✓ Ollama:', [m['name'] for m in r.json()['models']])
"
```

```bash
# pgvector 헬스체크
uv run python -c "
import psycopg
with psycopg.connect('postgresql://ragdemo:ragdemo@localhost:5433/rag_demo') as conn:
    with conn.cursor() as cur:
        cur.execute(\"SELECT extname FROM pg_extension WHERE extname='vector'\")
        print('✓ pgvector:', cur.fetchone())
"
```

---

## 7. 다음 단계

셋업이 끝나면 다음 순서로 코드 작성:

1. `data/corpus/*.md` — 한국어 그룹웨어 샘플 문서 5~10개 작성
2. `src/ingest.py` — 청킹 + 임베딩 + pgvector 적재
3. `src/retrievers/vector_retriever.py` — pgvector dense 검색
4. `src/retrievers/bm25_retriever.py` — BM25 + kiwipiepy 한국어 토크나이저
5. `src/retrievers/hybrid_rrf.py` — **핵심 차별화: 커스텀 BaseRetriever**
6. `src/retrievers/reranker.py` — bge-reranker-v2-m3 (없으면 1차 스킵)
7. `src/chain.py` — LCEL 파이프라인 조립
8. `data/eval_dataset.json` — 평가 질문 20개
9. `evaluate/ragas_eval.py` — RAGAS 평가 실행
10. `notebooks/comparison.ipynb` — PHP vs LangChain 비교 분석

---

## 시간 압축 팁 (마감 D-4)

- **Reranker는 1차에 스킵 OK**. 마감 직전 30분 안에 추가 가능
- **Parent-Child Chunking은 Phase 2로 명시** (README "다음 스텝"에 적기)
- **HyDE/Multi-Query는 적지 마라** (해놓고 안 한 상태가 가장 안 좋음)
- **eval_dataset 20개도 충분**. 100개 만들려다 시간 다 씀
- **GitHub push는 매일 1회 이상** (커밋 히스토리 자체가 어필 자료)
