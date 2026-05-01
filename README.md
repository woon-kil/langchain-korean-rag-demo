# 한국어 RAG 파이프라인 — LangChain + RAGAS

> 한국어 그룹웨어 도메인 문서 검색·답변 RAG 시스템을 LangChain LCEL로 구현하고
> RAGAS 4지표 + 자체 메트릭 3종으로 평가한 데모.
>
> 평가 데이터셋 20문 (HR/IT/재무/일반/교육 + 함정 1문) 기준 **6/7 메트릭 목표 통과**.
> 미달한 1개(Answer Relevancy)는 RAGAS의 한국어 RAG 알려진 한계로 분석.

---

## TL;DR

- **검색**: pgvector(HNSW) Dense + kiwipiepy/rank_bm25 Sparse → **RRF Fusion** (k=60, 병렬 호출)
- **생성**: ChatOllama(qwen3:32b `/no_think`) + Grounded Prompt (환각 방지 4원칙)
- **평가**: 자체 메트릭(MRR/Recall/Trap) + RAGAS(Faithfulness/AR/CP/CR), 모두 자동화
- **디버깅 스토리**: RAGAS Answer Relevancy 노이즈 추적 → 답변 출처 섹션이 역질문 생성을 교란하는 점 발견 → regex 전처리로 `LLM returned 1 generations` 경고 12회 → 0회 해결, Faithfulness +0.04 부수 향상

---

## 평가 결과

평가 데이터셋: 그룹웨어 도메인 한국어 질문 20개 (HR 6 / IT 5 / 재무 4 / 일반 2 / 교육 2 / 함정 1, 난이도 1~3)

| 영역 | 메트릭 | 결과 | 목표 | 판정 |
|---|---|---|---|---|
| **검색 품질** (자체) | MRR@5 | **0.9737** | ≥ 0.70 | ✅ +0.27 |
| | Recall@5 | **1.0000** | ≥ 0.80 | ✅ 만점 |
| | Trap Avoidance | **1.0000** | = 1.0 | ✅ 만점 (환각 방지 작동) |
| **답변 품질** (RAGAS, 2회 평균) | Faithfulness | **0.906** | ≥ 0.85 | ✅ |
| | Context Precision | **0.940** | ≥ 0.70 | ✅ |
| | Context Recall | **1.000** | ≥ 0.80 | ✅ 만점 |
| | Answer Relevancy | **0.535** | ≥ 0.75 | ⚠ 메트릭 한계 (아래 분석) |

### Answer Relevancy 한계 분석

RAGAS Answer Relevancy는 답변에서 N=3 질문을 LLM 역생성한 후 원래 질문과 코사인 유사도를 측정하는 메트릭이다. 한국어 답변에서 일관되게 0.5 부근의 천장이 관찰됐다. 원인 추정:

1. **임베딩 모델 편향**: RAGAS 기본 임베딩이 영어 벤치마크 기준 보정. 한국어 동의어/조사 변형으로 코사인 유사도가 일관되게 낮음.
2. **stochastic 노이즈**: 동일 설정 2회 측정에서 0.5427 ↔ 0.5273 자연 변동 ±0.015 관측. LLM 등급 업그레이드(gpt-4o-mini → gpt-4o)는 효과 없음.

다른 6개 메트릭(Faithfulness 0.91, Context Recall 1.0, Trap Avoidance 1.0 포함) 종합 시 답변 품질은 production-grade로 판단. 단일 지표가 아닌 다지표 종합 평가를 채택했다.

평가 결과 JSON: [`evaluate/results/eval_20260501_142135_tuning_v3_strip_sources.json`](evaluate/results/eval_20260501_142135_tuning_v3_strip_sources.json)

---

## 시스템 구조

```
질문
  ↓
[Hybrid Retriever (병렬 ThreadPoolExecutor)]
  ├─ Dense  (pgvector + bge-m3, HNSW ef_search 동적)        → Top-20
  └─ Sparse (kiwipiepy 형태소 + 어절 dual + rank_bm25)      → Top-20
  ↓
[RRF Fusion (k=60, 가중치 옵션)]
  ↓ Top-5
[Grounded Prompt (환각 방지 4원칙, [문서 N] 인용)]
  ↓
[ChatOllama qwen3:32b /no_think]
  ↓
답변 + 출처
```

---

## 의사결정 로그

면접 시 "왜?"라는 질문에 메트릭 또는 근거로 답변 가능하도록 정리.

### 1. pgvector + HNSW (Qdrant/FAISS 대신)

- 프로덕션 PHP 시스템과 동일 → 직접 비교 가능
- RDBMS 트랜잭션과 메타데이터 일관성 확보
- 운영 부담 0 (이미 PostgreSQL 인프라 보유)
- 데모 규모(11개 문서, 90청크)에서 성능 차이 없음

### 2. Hybrid Search (Dense + Sparse 둘 다)

- Dense는 의미적 유사성, Sparse는 정확 키워드 매칭
- 자체 측정 결과 같은 쿼리에서 두 retriever 결과가 의미 있게 다름 — 함께 쓸 가치 입증

### 3. RRF Fusion (Weighted Sum 아님)

- Dense/Sparse 점수 분포가 본질적으로 다름 (코사인 유사도 vs BM25 점수)
- RRF는 점수 무관 순위만 사용 → 안정적
- 표준 상수 `k=60` (Microsoft, Elastic 등 다수 채택)

### 4. kiwipiepy + BM25 (PostgreSQL FTS 아님)

- 의미 품사 필터(NN*, VV, VA, SL, SN, SH, NR) + 1글자 NNG/NNP 제외
- **하이브리드 토큰화**: 형태소 + 원본 어절 둘 다 인덱싱 → "결재선이" 같은 복합어 매칭 보강
- 모듈 레벨 싱글톤 캐시로 매 쿼리마다 인덱스 재구축 방지

### 5. LangChain `BaseRetriever` 상속

- LCEL 합성 자유 — 다른 컴포넌트(Reranker, HyDE 등)와 자연스럽게 연결
- Hybrid Retriever를 `RunnableLambda` 대신 클래스로 만들어 `langchain.callbacks` 추적 + 단위 테스트 용이

### 6. RAGAS + 자체 메트릭 양쪽 측정

- 검색 품질(MRR/Recall)과 답변 품질(Faithfulness)을 분리 디버깅
- 자체 메트릭은 결정론적 → 코드 변경 효과 즉시 확인
- RAGAS는 LLM 기반 → 답변 품질의 "사람 같은" 평가

### 7. (Phase 9-5 학습) RAGAS Answer Relevancy 노이즈 디버깅

- baseline 0.4720 → 가설 1: LLM 등급 부족 → gpt-4o로 업그레이드 → 0.4205 (효과 없음, 가설 기각)
- 가설 2: 답변 끝 "출처:" 섹션이 RAGAS 역질문 생성 LLM을 교란 → regex 전처리로 RAGAS에만 출처 섹션 제거 → 0.5427 + Faithfulness +0.04 + `LLM returned 1 generations` 경고 12회 → 0회 (가설 입증)
- 가설 3: 인라인 `[문서 N]` 인용 추가 제거 → 0.5071 (-0.04 효과로 보임) → **분산 측정으로 noise 범위 확인 후 가설 기각**, 채택 보류
- 결론: 단일 측정으로 메트릭 변경 효과 결론 금지. 분산 측정 후 변경 효과 vs 자연 변동 비교 필수.

---

## PHP 프로덕션 vs LangChain 데모 — 구현 비교

| 구성 요소 | PHP 프로덕션 | LangChain 데모 | 트레이드오프 |
|---|---|---|---|
| **Dense 검색** | PDO + pgvector 직접 SQL | 직접 SQL ([src/retrievers/vector_retriever.py](src/retrievers/vector_retriever.py), `langchain-postgres` PGVector 미사용) | LangChain의 PGVector 추상화 대신 직접 SQL을 의도적으로 유지 — PHP 비교가 1:1로 가능. `BaseRetriever` 상속만 차용 |
| **Sparse 검색** | PostgreSQL FTS (`ts_rank` + `tsvector`) | kiwipiepy + rank_bm25 (메모리 상주) | FTS = DB 트랜잭션 통합, 디스크 영속 / BM25 = 한국어 형태소 분석기 자유. 의도적 차별화로 비교 분석 가능 |
| **Fusion** | `array_merge` + 직접 RRF 루프 | `BaseRetriever` 상속 + `ThreadPoolExecutor` 병렬 | 직접 = 단순. LCEL = Dense/Sparse 동시 호출 + 다른 단계와 자연 합성 |
| **Prompt** | heredoc + `str_replace` | `ChatPromptTemplate` | 후자가 변수 검증 + 토큰 예산 추정 + LangSmith 추적 통합 |
| **Generation** | curl로 Ollama `/api/generate` | `ChatOllama` | 거의 동일, 스트리밍 핸들링이 LangChain 쪽 정돈 |
| **평가 메트릭** | PHP 직접 구현 (MRR, Recall) | RAGAS 라이브러리 + 자체 메트릭 | RAGAS = 자동화 + 커뮤니티 표준 / 자체 메트릭 = 도메인 특화(Trap Avoidance), stochastic 노이즈 회피 |

### 핵심 인사이트

1. **`BaseRetriever` 상속의 가치**: LCEL `RunnablePassthrough.assign(answer=...)` 한 줄로 `retriever | prompt | llm | parser` 합성 가능. PHP에서 같은 합성을 하려면 클래스 메서드를 명시적으로 chain 호출해야 했음.
2. **메트릭 자동화의 함정**: RAGAS는 라이브러리만 import하면 끝나는 듯 보이지만, 답변 형식과 메트릭 동작 메커니즘의 미스매치(이 데모: "출처:" 섹션이 Answer Relevancy 역질문 생성 교란)를 디버깅하지 않으면 점수가 잘못 나온다. **메트릭을 신뢰하기 전에 메트릭을 디버깅하라**는 교훈.
3. **추상화 비용**: `langchain-postgres` PGVector는 메타데이터 필터링 인터페이스가 제한적이라 직접 SQL을 유지함. LangChain 추상화를 일률 채택하지 않고, 케이스별로 PHP와 동일 SQL 유지가 비교 신뢰성을 확보.

---

## 빠른 시작

### 사전 요구사항

- macOS / Linux
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Docker + Docker Compose
- [Ollama](https://ollama.com/) 호스트에서 실행
  ```bash
  ollama pull bge-m3        # 임베딩 1024차원
  ollama pull qwen3:32b     # 생성 (VRAM 부족 시 qwen3:8b로 .env 변경)
  ```

### 설치 및 실행

```bash
# 1. 저장소 클론 + 의존성
git clone <repo-url>
cd langchain-korean-rag-demo
uv sync

# 2. 환경 변수
cp .env.example .env
# .env 편집:
#   OPENAI_API_KEY=sk-...                      # RAGAS OpenAI 평가 사용 시
#   RAGAS_LLM=openai:gpt-4o-mini               # provider:model 콜론 구분
#   RAGAS_EMBEDDINGS=openai:text-embedding-3-small
# 비용 부담 시 RAGAS_LLM=ollama:qwen3:32b 로 로컬 평가 가능

# 3. PostgreSQL + pgvector
docker compose up -d postgres

# 4. 청킹 검증 (DB 없이 메모리)
uv run python -m scripts.verify_chunking

# 5. 청킹 + 임베딩 + 적재 (90청크)
uv run python -m src.ingest --truncate

# 6. 단일 쿼리
uv run python -m src.chain "재택근무 코어타임 알려줘"

# 7. 평가 (자체 메트릭만, 빠름)
uv run python -m evaluate.ragas_eval --skip-ragas --tag custom_only

# 8. RAGAS 전체 평가
uv run python -m evaluate.ragas_eval --tag baseline_v1
```

---

## 프로젝트 구조

```
.
├── data/
│   ├── corpus/                        # 한국어 그룹웨어 11개 문서 (HR/IT/재무/일반/교육)
│   ├── corpus_manifest.json           # doc_id → category/subcategory/topics 매핑
│   └── eval_dataset.json              # 평가 질문 20개 + 정답 + relevant_doc_ids
├── scripts/
│   ├── init.sql                       # pgvector 확장 + doc_chunks 테이블 + HNSW 인덱스
│   └── verify_chunking.py             # DB 없이 청킹 결과 시각 확인
├── src/
│   ├── config.py                      # PG_DSN, OLLAMA_BASE_URL, RAGAS_LLM 등
│   ├── chunking.py                    # 헤딩 인지 + 머리말 병합 + heading_path prefix
│   ├── ingest.py                      # bge-m3 임베딩 + UPSERT
│   ├── chain.py                       # LCEL: retrieval | prompt | llm
│   ├── prompts.py                     # Grounded Prompt + format_context
│   └── retrievers/
│       ├── vector_retriever.py        # pgvector dense (직접 SQL, BaseRetriever 상속)
│       ├── bm25_retriever.py          # kiwipiepy + rank_bm25 한국어 BM25
│       └── hybrid_rrf.py              # N개 retriever RRF Fusion (병렬, 가중치)
├── evaluate/
│   ├── metrics.py                     # MRR@k, Recall@k, Trap Avoidance
│   ├── ragas_eval.py                  # RAGAS 평가 + 자체 메트릭 통합 + 출처 섹션 strip
│   └── results/                       # 평가 결과 JSON (baseline + tuning 시리즈)
├── docker-compose.yml                 # pgvector pg16, 포트 5433
├── pyproject.toml                     # uv 의존성
└── .env.example
```

---

## 한계 및 다음 스텝

- **데이터셋 크기**: 평가 20문은 면접 데모용. 프로덕션은 100+ 권장. 코퍼스 커버리지 100% 달성으로 11개 문서가 모두 한 번 이상 평가에 등장하도록 설계.
- **Cross-encoder Reranker 미적용**: 데모 단순화. Plans.md "Next Steps"에 Phase 2 작업으로 표기. Hybrid RRF가 이미 MRR 0.97 달성으로 Reranker 효과 검증 우선순위 낮춤.
- **HyDE / Multi-Query Expansion 미적용**: 동일 사유 (Phase 2).
- **Parent-Child Chunking 미적용**: 1차 단일 청킹. 청크 평균 200자 / 최대 422자로 Lost-in-the-Middle 위험 낮춤.
- **RAGAS Answer Relevancy 한국어 한계**: 다지표 종합 평가로 보완 중. **자체 LLM-as-judge AR 메트릭 추가**가 다음 후보.
- **Production 인증/멀티테넌시 미적용**: 데모 범위. 프로덕션 PHP 시스템에는 적용됨.

---

## 라이선스

MIT (코드). `data/corpus/`는 본 데모용으로 작성한 합성 그룹웨어 문서 — 실제 회사 정보 아님.

---

## 작성자

Woon-Kil Sui — 한국어 그룹웨어 RAG 시스템 풀스택 엔지니어 (PHP 프로덕션 운영 중, 본 데모는 LangChain 학습 + 비교 분석)
