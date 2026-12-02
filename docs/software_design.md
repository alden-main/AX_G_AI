# AX-G AI 소프트웨어 설계서

> 기준: 2026-12-02, 커밋 `25af6cf`. 요구사항(`R-*`)은 [requirements.md](requirements.md), 구현 Step(`P-*`)과 남은 작업은
> [implementation_plan.md](implementation_plan.md)를 따른다. 모듈별 상세 표·환경 변수·데이터 흐름 다이어그램은
> [current_architecture.md](current_architecture.md)에 있으므로 여기서는 설계 결정과 경계만 다룬다.
> D-ID는 코드 주석이 참조하므로 바꾸지 않는다. 새 구현은 해당 D-*를 먼저 고친 뒤 코드를 바꾼다.

**상태 표기**: `완료` = 코드·테스트에 반영됨. `완료 · 운영 확인 남음` = 코드는 끝났고 실데이터·실제 외부 호출·서버 측정이 남음(괄호의 `P-R*`).
D-01~D-39, D-41, D-42가 구현되었다. D-40(음성 전처리)은 보류다(3절 머리 표).

## 1. 적용한 설계 관점

| 관점 | 적용 위치 | 이유 |
|---|---|---|
| Ports & Adapters | Provider(`services/ports.py` ↔ `adapters/openai.py`), 문맥 저장소(`ContextStore` ↔ 메모리·Redis), 말뭉치 원천(`CorpusSource` ↔ 파일·PostgreSQL), OCR(`OcrClient` ↔ OpenAI·NCP), STT(`SpeechToTextClient` ↔ OpenAI·OpenAI 호환 로컬 Whisper) | Provider·저장소·OCR·STT 엔진을 바꿔도 서비스 코드가 변하지 않고, 테스트에서 가짜 구현을 쓴다 |
| 단일 PHI 경계 | `adapters/main_bridge.py` | 식별정보 제거를 한 곳에서만 하면 새 입력 경로가 이를 우회하는지 검토하기 쉽다 |
| 불변 스냅샷 + 원자적 교체 | `services/corpus_snapshot.py`, `corpus_store/live.py`, `pg_release.py` | 요청 도중 데이터가 바뀌어도 근거·규칙·DUR 결과가 한 버전으로 일관된다 |
| 결정적/확률적 분리 | 판정(규칙·용량·DUR·질문 사실·처방전 코드 대조)은 코드, 문장 생성·소견 추출·OCR만 모델 | 안전과 관련된 판정을 모델 출력이 바꿀 수 없게 한다(R-N06) |
| 코드가 사실을 정하고 모델은 문장만 쓴다 | 프롬프트 데이터 정리(D-19), DUR·기록·인식 결과 블록(D-20, D-23, D-28), 문장 검증(D-21) | 작은 자체 모델은 프롬프트 규칙을 지키지 않는 일이 있었다(날짜 차용·예시 수치 누출·DUR 결론 뒤집기). 코드로 검사할 수 있는 성질은 생성 전후를 코드가 보장한다 |
| 모델 프로필 | `compact`·`capable`(D-06, D-20) | 공통 코어는 하나로 두고 모델 성능에 따라 갈리는 부분만 설정으로 바꾼다 |
| 출시 게이트 | `benchmarks/gate.py`(D-22) | 확률적 출력의 품질 하한을 배포 전에 같은 기준으로 판정한다 |
| Fail-closed 설정, 기능별 대체 | `runtime.py` | 설정 오류는 서비스 거부, 선택 의존성(DB·Redis·OCR·STT·공개 약 데이터) 장애는 기능 축소로 처리 |
| 입력 초안과 확정 분리 | 음성 전사(D-37) | STT는 확률적이라 약품명·숫자를 잘못 들을 수 있다. 전사문은 의사가 확인·수정하는 입력 초안으로만 돌려주고, 질문으로 확정하는 것은 Bridge 화면이다. 전사 API가 답변까지 만들면 오인식이 확인 없이 판정·답변으로 이어진다 |
| 같은 이미지·프로필별 프로세스 | `AX_G_API_PROFILE`(D-26), `compose.consumer.yaml`(D-31) | 의료진용과 일반 사용자용은 신뢰 경계와 답변 정책이 다르다. 코드·데이터 계층·이미지는 하나로 두고 라우트·의존성·네트워크·비밀값은 프로세스 단위로 나눈다. 프런트엔드 분기는 경계가 아니다 |

## 2. 구성

```mermaid
flowchart TB
    subgraph Entry[진입]
        API[api.py\n임상 라우트]
        CAPI[consumer_api.py\n일반 사용자 라우트]
        EDGE[edge.py\n미들웨어·오류·SSE·속도 조절]
        RT[runtime.py + config.py\n설정 검증·프로필별 조립]
    end
    subgraph Svc[services]
        Ground[clinical_grounding]
        Chat[clinical_chat + prompts/clinical]
        AS[answer_stream\nanswer_review · answer_verification]
        Rec[clinical_recommendation\nrules·doses·presentation·schema]
        Ev[clinical_evidence]
        Dur[dur_check]
        Facts[question_facts]
        Map[emr_mapping + clinical_corpus]
        Calc[clinical_calculations\nclinical_dosing]
        Snap[corpus_snapshot]
        CS[patient_context_store]
        CH[consumer_health + prompts/consumer]
        PX[prescription]
        DI[drug_info]
        SP[speech\n전사문 정리·비식별화]
    end
    subgraph Adp[adapters · 저장소]
        MB[main_bridge\nPHI 경계]
        OA[openai / provider]
        OCR[openai_ocr · ncp_ocr]
        STT[openai_stt]
        RD[redis_context_store]
        Live[corpus_store.live]
        Ret[corpus_store.retriever\nembedding · rules]
        DR[dur_store.reader]
        DIR[drug_info_store.reader]
        PR[pg_release + migrations]
    end
    subgraph Off[오프라인 도구]
        LC[ax-g-ai-load-corpus]
        BD[ax-g-ai-build-dur / load-dur]
        BDI[ax-g-ai-fetch-easy-drug\nbuild-drug-info / load-drug-info]
        RF[ax-g-ai-reference-db]
    end
    API & CAPI --> EDGE
    API --> MB --> CS
    API --> Ground --> Ev & Rec & Dur & Facts
    Ground --> Chat --> AS --> OA
    API -.STT 켜짐.-> SP --> STT
    CAPI --> OCR
    CAPI --> PX --> Dur & DI
    CAPI --> CH --> AS
    CH --> Ev
    Rec --> Map & Calc
    Snap --> Ev & Rec & Dur
    Live --> Snap
    Live --> Ret & DR
    DIR --> DI
    CS -.구현.- RD
    LC & BD & BDI --> PR
```

의존 방향은 `corpus`·`jsonl` ← `services` ← `adapters`·`corpus_store`·`dur_store`·`drug_info_store` ← `api`·`consumer_api`·`runtime` 한 방향이고,
오프라인 도구는 요청 경로 서비스를 import하지 않는다(D-17). `consumer` 모듈은 PHI 경계(`main_bridge`)·문맥 저장소·임상 채팅·임상 API를
import하지 않는다(R-N18).

```text
runtime ─ profile=clinical → api.create_app                    (/internal/v1/...) ─┐
        └ profile=consumer → consumer_api.create_consumer_app  (/v1/consumer/...) ─┤→ edge(SSE·오류·로그)
                                                                                   └→ 같은 CorpusSource(말뭉치·DUR)·ProviderClient
```

## 3. 설계 결정

| 영역 | D-ID | 상태 |
|---|---|---|
| 임상 API·조립·PHI·저장소·Provider | D-01~D-05 | 완료 |
| 요약·채팅·근거·검색·스냅샷 | D-06~D-09 | 완료 |
| 규칙·용량·DUR | D-10~D-12 | 완료(검사값 추이 변수 포함. DUR 약사 검토·추가 목록은 P-R02~P-R04) |
| 데이터 저장·변환·매처·계산·구조 규칙 | D-13~D-17 | 완료 |
| 배포 | D-18 | 완료 |
| 답변 안전 장치·게이트·기록 블록·출력 속도 | D-19~D-24 | 완료 |
| 커밋별 배포 압축 파일 | D-25 | 완료 |
| 일반 사용자 프로필 | D-26~D-29, D-31, D-32, D-35 | 완료 |
| OCR 경계 | D-30 | 완료 · 운영 확인 남음(실제 호출·인식률 P-R15) |
| 공개 약·상병 데이터 | D-33, D-34 | 완료 · 운영 확인 남음(원본 미적재 P-R15) |
| 의료진 음성 입력 | D-36~D-39, D-41, D-42 | 완료 · 운영 확인 남음(실제 엔진 호출·인식 품질 P-R16). D-40 전처리는 보류 |

### D-01. API 계층 (`api.py`)
- 연결: R-F01, R-F05, R-F06, R-F11, R-F22, R-N01, R-N02, R-N10, R-N14
- 상태: 완료
- 책임: 요청 모델 검증(허용되지 않은 필드 거부), 도메인 예외 → 오류 코드 변환, SSE 직렬화, `X-Request-ID`, lifespan 자원 정리. 공통 미들웨어·오류 처리·SSE 전송은 `edge.py`(D-26)에 있고 `api.py`는 그 이름을 다시 내보낸다.
- 답변 엔드포인트는 SSE `/stream`뿐이다(Bridge가 스트리밍만 쓴다). 준비 함수(`_prepare_context`, `_summary_call`, `_chat_call`, `_recommendation_call`)가 만든 `_Call`(Provider 인자 + `meta`)을 `_stream`으로 보낸다. `meta`는 값이 없는 필드를 뺀다. `meta.assessment` 구조는 [assessment_schema.md](assessment_schema.md).
- 스트림: 첫 delta를 받은 뒤 HTTP 200을 확정한다. 그 전 실패는 JSON 오류, 이후 실패는 `error` 이벤트(`done` 없음). Provider 스트림은 별도 작업(`_pump`) 하나가 처음부터 끝까지 읽어 큐로 넘긴다(pydantic-ai·httpx 스트림이 잡은 anyio cancel scope를 다른 작업에서 닫으면 `RuntimeError`). 클라이언트가 끊으면 그 작업을 취소해 같은 작업 안에서 `aclose`한다. 전송 쪽(`events`)은 큐의 텍스트를 출력 속도 조절(D-24)로 나눠 보낸다.
- 오류 코드(`errors.py`): `INVALID_REQUEST` 400, `PATIENT_MISMATCH` 403, `PATIENT_CONTEXT_NOT_READY` 404, `EMR_UNAVAILABLE`·`AI_PROVIDER_UNAVAILABLE` 502, `RECOMMENDATION_UNAVAILABLE` 503, `INTERNAL_ERROR` 500.

### D-02. 설정과 조립 (`config.py`, `runtime.py`)
- 연결: R-F09, R-F30, R-F33, R-F37, R-N03, R-N04, R-N14
- 상태: 완료
- `pydantic-settings`로 환경 변수를 검증한다. 오류가 있으면 모든 요청에 오류를 돌려주는 앱을 만들고, 로그에는 필드명·사유만 쓴다.
- 선택 의존성 대체 규칙:

| 의존성 | 정상 | 기동 시 연결 실패 | 기동 후 실패 |
|---|---|---|---|
| PostgreSQL(말뭉치) | 하이브리드 검색·DB 규칙·라이브 교체 | 근거·규칙 모두 파일 말뭉치(기동 시점 고정) | 현재 스냅샷 유지 |
| PostgreSQL(DUR) | 활성 데이터셋 점검 | DUR 끔(파일 대체 없음) | 현재 스냅샷 유지 |
| PostgreSQL(`drug_info`, consumer) | 기동 시 활성 데이터셋을 메모리로 | `drug_info_unavailable` 경고, 공개 약 정보 없이 분석 | 기동 시 읽은 값 유지 |
| 임베딩 서버 | 벡터 + 어휘 | 어휘 검색만 | 해당 요청 어휘 검색 |
| Redis(clinical) | 공유 문맥 | 프로세스 메모리 | `EMR_UNAVAILABLE` |
| OCR 키(consumer) | 처방전 분석 | `ocr_unavailable` 경고, 처방전만 503 | 해당 요청 `OCR_FAILED` |
| 참조 SQLite | 질문 참조 | 끔 | — |

- 기동 대기: `AX_G_DEPENDENCY_STARTUP_WAIT_SECONDS` 동안 `psycopg_pool`(`open_pool(..., wait_seconds)`)과 redis-py `Retry`가 재연결한다. 별도 대기 루프는 없다.
- 서버는 `uvicorn --factory ax_g_ai.runtime:create_runtime_app`으로 기동한다.
- 추천 입력 상한(`AX_G_RECOMMENDATION_MAX_POSSIBLE`·`_MAX_EVIDENCE`)과 스트림 출력 속도(`AX_G_STREAM_CHUNK_CHARS` 0~64 기본 4, `AX_G_STREAM_CHUNK_INTERVAL_MS` 1~500 기본 25)를 `RuntimeSettings`에서 검증해 넘긴다. `create_app` 기본값은 속도 조절 끔(테스트·직접 조립은 문장 단위 그대로).

### D-03. PHI 경계 (`adapters/main_bridge.py`, `services/deidentified_snapshot.py`)
- 연결: R-F01, R-F02, R-F03
- 상태: 완료
- 원문 EMR을 허용 목록 필드와 고정 단위로 정규화하고, 그 밖의 최상위 필드는 `additional_clinical_data`에 남기되 식별자 키를 재귀 제거한다. 식별자 키 목록은 `deidentified_snapshot.py`에만 정의한다.
- 바깥 `patient_id`와 원문 환자 ID를 대조한다(`PatientMismatchError`). 스키마 오류는 `PatientContextUnavailableError`.
- 저장된 문맥이 곧 Provider 입력이다. 질문·`reference_record`·`clinical_note`는 이 경계를 거치지 않으며 Bridge가 관리한다.

### D-04. 환자 문맥 저장소 (`services/patient_context_store.py`, `adapters/redis_context_store.py`)
- 연결: R-F01, R-F02, R-F04, R-N04
- 상태: 완료
- 인터페이스 `ContextStore`(async `get`·`put`·`discard`). 기본은 TTL·최대 개수 제한 메모리, 설정 시 Redis(asyncio, 키 = 환자 ID SHA-256, 같은 TTL).
- 저장 값: 비식별 문맥 JSON, 규칙 입력(`rule_source`), 준비 당시 말뭉치 릴리스. 더 새 릴리스가 활성화되면 저장된 규칙 입력으로 사실을 다시 매핑한다.
- 준비 시작 시 같은 환자의 문맥을 먼저 지운다(실패해도 복구하지 않음).

### D-05. Provider 경계 (`services/ports.py`, `adapters/openai.py`, `adapters/provider.py`)
- 연결: R-F21, R-F23, R-F31, R-F32, R-N01, R-N10, R-N13
- 상태: 완료
- 서비스는 `ProviderClient`와 요청·응답·오류 타입만 안다. 구현은 Pydantic AI `Agent`(`PydanticAIProviderClient`, 작업(`operation`)마다 하나)이며 모델 설정이 Provider 차이를 맡는다: `OpenAIResponsesModel`(`openai_store=False`, 추론 강도 compose 기본 `low` — `medium`이면 첫 글자가 약 5초 → 20초) / `OpenAIChatModel`(vLLM·SGLang).
- 자체 모델(`openai_compatible`) 전용 설정: `AI_TEMPERATURE`, `AI_REPETITION_PENALTY`(`extra_body`), `AI_SYSTEM_PROMPT_PREFIX`(모든 지시문 앞 신원 문장), `AI_DISABLE_THINKING`, `AI_NO_THINKING_OPERATIONS`(작업별 `chat_template_kwargs.enable_thinking=false`, 다른 `extra_body` 유지). OpenAI Provider에 이 값들을 주면 기동을 거부한다.
- 포트: `respond`(텍스트, 현재 미사용), `respond_structured(request, 모델)`(Pydantic 모델을 `NativeOutput`으로 넘겨 strict JSON Schema·응답 검증 — 메모 소견 추출), `stream`(모든 답변). 비었거나 잘렸거나 모델과 맞지 않는 답은 `ProviderOutputError`.
- 사고 소진 재요청(R-F31): '답 생성 전 토큰 한도 초과'(`UnexpectedModelBehavior`)를 `ProviderThinkingExhaustedError`로 분류하고, 자체 모델에서 사고가 켜진 요청이면 사고 끔 설정으로 한 번 다시 보낸다(아직 아무것도 보내지 않은 시점). 로그 `provider_thinking_exhausted operation retried_without_thinking`.
- 사고 길이 상한(R-F32): `AI_THINKING_BUDGET`이 있으면 `extra_body`에 `custom_logit_processor`(SGLang `Glm4MoeThinkingBudgetLogitProcessor` 이름 참조 직렬화 — 클래스 코드를 보내지 않는다)와 `custom_params.thinking_budget`을 넣는다.
- 스트림 종료(R-N10): Pydantic AI `run_stream`은 다 읽기 전에 `aclose`하면 멈추므로 전용 작업에서 읽어 큐로 넘기고, 호출자가 닫으면 그 작업을 취소한다(HTTP 연결도 끊겨 Provider 생성이 멈춘다).
- 호출 하나는 모델 요청 하나다: 출력 재시도 없음(`retries=0`), `finish_reason`이 `stop`이 아닌 응답과 빈 응답은 `OpenAIProviderError`. SDK Client 하나가 연결 풀을 공유하고 첫 토큰 전 연결 오류·429·5xx를 `AI_MAX_RETRIES`만큼 재시도한다.
- 사용량 로그(R-N13): `provider_usage operation input_tokens output_tokens reasoning_tokens`(없으면 `-`). 본문 없음.
- 추적: `OTEL_EXPORTER_OTLP_ENDPOINT`가 있으면 OpenTelemetry GenAI span을 OTLP/HTTP로 보낸다. `AI_TRACE_CONTENT=true`일 때만 본문을 담는다. Provider 오류 응답 본문은 span 예외 이벤트에 남으므로 추적 저장소는 내부망 전용이다.
- `openai_compatible`은 `OPENAI_*` 환경 값과 SDK 기본 Key를 읽지 않는다(자격 증명 격리).

### D-06. 요약·채팅 서비스 (`services/clinical_chat.py`, `services/answer_review.py`, `prompts/clinical.py`)
- 연결: R-F01, R-F05, R-F06, R-F26, R-F27, R-F29, R-N11
- 상태: 완료
- 요약(환자 준비·1회 요약)·채팅·추천·DUR 해설은 모두 텍스트 스트림이다. 처리 계층(바깥 → 안, 구현은 D-32의 공용 `VerifiedStream`):
  1. 문장 검증(D-21): 첫 문장이 걸리면 한 번 다시 요청, 이후 걸린 문장은 빼고 `OMISSION_NOTE`, 통과 문장이 없으면 고정 안내.
  2. 앞부분 점검(`answer_review.check_opening`): 질문 되풀이는 잘라 내고, 되풀이뿐·JSON이면 첫 조각 전에 한 번 다시 요청, 두 번 모두 쓸 수 없으면 고정 안내(`fallback_answer`, 200). 버린 스트림은 `aclose`.
  3. Provider `stream`.
- 채팅·추천 끝에는 DUR 점검 블록(D-20)을, 요약 끝에는 기록 블록(D-23)을 붙인다. DUR만 묻는 질문은 `_server_answer`가 블록을 먼저 보내고, `capable`은 `_dur_commentary`(작업 `dur_commentary_stream`, 실패 시 경고 로그만)로 해설을 잇는다.
- 모델 프로필(`AX_G_MODEL_PROFILE`): DUR 규칙 문구만 다르다(`compact`: 본문 판단 금지 / `capable`: DUR 사유·근거 범위 설명과 근거를 붙인 검토 선택지 허용). 프롬프트 판(`prompt_version`)에 `-en`·`-capable`을 붙인다.
- 메모 소견 추출은 규칙 어휘를 enum으로 둔 동적 모델(`finding_extraction_output`)로 받는다. `ProviderOutputError`이면 소견 없이 진행하고(`findings_used`로 드러남), 전송 실패는 `AI_PROVIDER_UNAVAILABLE`.
- 요청마다 `operation`과 `prompt_version`(`prompts/clinical.py`의 SHA-256 앞 12자리)을 추적 span에 남긴다. 프롬프트 순서는 고정 지시 → 환자 EMR → 요청별 참조·근거·규칙·형식·질문(같은 환자 후속 질문의 prefix cache 재사용).

### D-07. 근거 조립과 질문 사실 (`services/clinical_grounding.py`, `services/question_facts.py`)
- 연결: R-F05, R-F10, R-F15, R-F25, R-F28, R-N06
- 상태: 완료
- 채팅·추천 요청 하나에 스냅샷 하나를 잡고 근거 검색·규칙 평가 포함 여부·DUR·용량을 결정해 Provider 입력과 응답 필드를 만든다. `api.py`는 직렬화만 한다.
- 소견 우선순위: 명시 `findings` > 메모 추출(LLM) > 질문 사실(규칙). 상태 변화 표현이 있으면 질문 값이 메모보다 우선하고, 없이 서로 다르면 적용하지 않고 `finding_conflicts`로 돌려준다.
- 추천 의도(`asks_for_recommendation`), 진단·검사 의도(`asks_for_clinical_rules`), DUR만 묻는 질문(`asks_only_for_dur`), 임신 진술은 정규식으로 판정한다. 묻는 표현("임신 여부 확인")은 판정하지 않는다.
- 채팅의 규칙 결과는 의도별로 싣는다(R-F28): 진단·검사 질문은 규칙 항목 전체와 근거 문단, 약·처방·임신·용량 질문은 `_medication_view`(DUR·용량만), 그 밖은 `check_medications`(현재 처방 DUR 경고만). DUR만 묻는 질문은 근거를 검색하지 않는다.
- 소견 추출과 근거 검색은 서로 의존하지 않으므로 동시에 실행한다.

### D-08. 근거 인용과 검색 (`services/clinical_evidence.py`, `corpus/gate.py`, `corpus_store/retriever.py`, `corpus_store/embedding.py`)
- 연결: R-F07, R-F08, R-F09, R-N07, R-N09
- 상태: 완료
- 인용 게이트는 Python `is_citable` 하나와 DB `citable_evidence` 뷰 하나뿐이며 같은 규칙이다. 미검수 포함 여부만 설정 인자다.
- 출처 표시 전용(`AX_G_ATTRIBUTED_SOURCES_ONLY`)이면 라이선스·제목 없는 출처의 항목을 뺀다. 출처는 국내 > 미국 > 유럽 > 그 밖 순으로 정렬하고, 국내 기준이 대체한 국외 근거는 `priority: reference`.
- PostgreSQL 검색: 릴리스의 인용 가능 문단을 메모리 BM25 색인에 올리고, 질문 벡터(TEI, KURE-v1, 1024차원)로 pgvector HNSW 검색, 각 상위 30건을 RRF로 합산 + 개념 가산. 어휘 점수 또는 유사도 하한(`AX_G_EVIDENCE_SIMILARITY_FLOOR`, 기본 0.6)을 넘어야 인용한다.
- `search_evidence(retriever, question, limit)`를 임상·일반 사용자 서비스가 같이 쓴다(검색 실패는 경고 로그 후 빈 결과). `evidence_payload`(번호 붙은 근거)도 이 모듈에 있다.
- 응답에는 경고 문구를 넣지 않는다. `review_status`는 데이터로만 둔다.

### D-09. 말뭉치 스냅샷과 라이브 교체 (`services/corpus_snapshot.py`, `corpus_store/live.py`)
- 연결: R-F18
- 상태: 완료
- 스냅샷 = 근거 검색기 + 규칙 말뭉치 + DUR 점검기(같은 릴리스·데이터셋). 요청은 시작할 때 하나를 읽어 끝까지 쓴다.
- 백그라운드 스레드가 `AX_G_CORPUS_REFRESH_SECONDS`(기본 60)마다 활성 릴리스·DUR 데이터셋 ID를 조회하고, 바뀌면 새 스냅샷을 전부 만든 뒤 한 번의 대입으로 교체한다. 빌드 중 다른 버전이 활성화되거나 빌드가 실패하면 기존 스냅샷을 유지한다.

### D-10. 규칙 평가 2단계 (`services/clinical_recommendation/`, `services/emr_mapping.py`, `services/clinical_corpus.py`)
- 연결: R-F10, R-F11, R-F17, R-F30, R-N06, R-N09
- 상태: 완료(병원 코드표는 P-R06)
- EMR 검사·처방·상병을 말뭉치 개념과 사이트 코드 매핑(`AX_G_SITE_CODE_MAP_PATH`)으로 `PatientFacts`로 바꾼다. 단위·범위 검사를 통과한 값만 사실이 되고, 실패는 `mapping_issues`.
- 추이 변수(`emr_mapping._trends`, P-R07): 개념마다 최신 값 외에 단위·범위 검사를 통과한 날짜 있는 값 전부를 시계열로 모은다(같은 시각은 뒤 값, 시간대 있는 시각은 서울 시간으로 맞춤). 계산은 결정적이며 비교할 값이 없으면 변수를 만들지 않는다(`missing`). 결과는 `LabValue(matched_by="derived")`로 더하고 `raw_unit`에 계산 방법을, `test_date`에 최신 측정일을 넣는다.

| 변수 | 입력 | 계산 |
|---|---|---|
| `SCr_rise_mg_dl_48h` | SCr | 최신 값 − 최신 측정 전 48시간 안 이전 값의 최저값 |
| `SCr_rise_pct_7d` / `SCr_rise_pct_4wk` | SCr | (최신 값 ÷ 이전 7일 / 28일 안 최저값 − 1) × 100 |
| `Na_rise_24h` | Na | 최신 값 − 이전 24시간 안 최저값 |
| `eGFR_change_pct` | eGFR 시계열 | (최신 값 ÷ 직전 측정값 − 1) × 100 |
| `UACR_ratio_to_prior` | UACR | 최신 값 ÷ 직전 측정값 |
| `eGFR_decline_per_year` | eGFR 시계열 | 최신 측정 전 2년 안 값들의 최소제곱 기울기 × −365.25(감소가 양수). 값 2개 이상·기간 90일 이상일 때만 |
| `FPG_confirmed_count_ge126` | FPG | 126 mg/dL 이상인 측정 날짜 수(날짜 있는 FPG가 하나라도 있을 때) |

  eGFR 시계열은 검사실 보고 eGFR이 2개 이상이면 그것을, 아니면 크레아티닌마다 CKD-EPI 2021(현재 나이·성별, 18세 이상)로 계산한 값을 쓴다(두 출처를 섞지 않는다). 기준 정의가 원문에 없는 `SCr_rise_pct`·`weight_loss_pct`·`HBsAg_positive_months`는 계산하지 않는다(요구사항 6절 확인 필요).
- 규칙 조건식은 3값 논리(참·거짓·모름)로 평가해 `met`/`possible`과 `matched`/`missing`을 만든다.
- 정렬: `primary` → `reference`, `met` → `possible`, 기록·처방·검사값 근거 → 나이만 맞는 선별. `possible`(과 `reference`)은 최대 `AX_G_RECOMMENDATION_MAX_POSSIBLE`(기본 12)개, 규칙 근거 문단은 `AX_G_RECOMMENDATION_MAX_EVIDENCE`(기본 10)개. 줄이면 `meta.assessment`와 AI 입력이 함께 줄어든다.
- 규칙 근거 문단은 검색이 아니라 같은 `claim_id`로 직접 연결하고, 번호는 응답 `evidence[].n`과 맞춘다.
- 결과 모델은 `schema.py`(Pydantic)이며 [assessment_schema.md](assessment_schema.md)의 필드 표는 `schema_doc`이 생성한다(`--check`로 불일치 검출).
- `ClinicalRecommender.dur`(읽기 전용)로 스냅샷의 DUR 점검기를 처방전 분석(D-29)에 내준다.

### D-11. 용량 참고 3단계 (`services/clinical_dosing.py`, `clinical_recommendation/doses.py`)
- 연결: R-F12, R-N06
- 상태: 완료
- 계산식은 숫자·변수·사칙연산·괄호·`min`/`max`·범위만 허용하는 전용 해석기로 계산한다(`eval` 없음, 모르는 문법이면 그 규칙 생략).
- 신기능 구간은 규칙이 지정한 지표(eGFR·CrCl)의 환자 값으로 고르며 서로 대신하지 않는다. 처방 1일 용량은 mg 계열 단위·1일 간격일 때만 계산한다.
- 18세 미만·나이 미상은 계산하지 않고, 입력이 없으면 `missing`. 국외 출처는 그 지역으로 표시한다.

### D-12. DUR 점검 (`services/dur_check.py`)
- 연결: R-F13, R-F14, R-N06
- 상태: 완료(별칭 약사 검토 P-R02, 노인 기준 나이 P-R03, 용량·기간 목록 P-R04)
- 현재 처방: `medCode` → 제품 → 성분코드 일치로만 병용(성분 쌍)·연령·임부·노인 규칙을 찾는다. 비고는 그대로 보여주고 평가하지 않는다. `DurChecker.product(code)`로 제품표를 공개 조회한다(D-29).
- 질문의 추가 약: 성분 키(영문 성분명에서 염·수화물 단어 제거) 또는 한글 성분명으로 찾는다.
  - 대상은 단일 성분 제품코드뿐이다. 한 성분코드의 제품 행이 여러 성분을 가리키거나 규칙 목록에 다른 구성 성분이 나오면 복합제로 본다.
  - 한글 이름은 제품명 괄호에서 성분명을 읽고 포장·수출 표기는 제외한다. 각 한글 이름은 그 이름을 쓰는 제품의 코드에만 연결한다.
  - 같은 성분의 다른 표기는 별칭 표(`_SAME_INGREDIENT`)로 합친다(약사 검토 대상).
  - 이미 복용 중인 성분(복합제는 구성 성분 단위)이면 추가 약으로 점검하지 않는다.
- 판정 상태: 임신 기록 → `met`, 15–49세 여성에서 임신 미상 또는 메모·질문 충돌 → `possible`. 나이 미상 → 연령금기 판정 안 함. 노인 기준 `ELDERLY_AGE = 65`.
- 상세 근거와 수정 전후 비교: [dur_name_matching_review.md](dur_name_matching_review.md).

### D-13. 버전 저장소와 마이그레이션 (`pg_release.py`, `*/migrations/`, `corpus_store/loader.py`, `dur_store/loader.py`)
- 연결: R-F08, R-F18, R-F19
- 상태: 완료
- 적재 단위(`corpus.corpus_release`, `dur.dataset`, `drug_info.dataset`)를 행으로 쌓고 부분 유일 인덱스로 활성 하나를 보장한다. 새 행은 비활성으로 넣고 건수·해시 검증 후 한 트랜잭션에서 활성 전환. 같은 내용 해시면 재사용, 오래된 데이터셋은 정리.
- 마이그레이션: 패키지 리소스 `NNNN_name.sql`을 번호순으로, `schema_version`에 없는 것만, advisory lock + 단일 트랜잭션으로 적용. 적용된 파일은 수정하지 않는다(새 변경은 `0002_*.sql`).
- 임베딩은 입력 SHA-256 키로 재사용하고, 사전 계산 파일(`corpus/embeddings/<model>.jsonl`)을 표본 일치 확인 후 우선 사용한다.

### D-14. 오프라인 데이터 변환 (`dur_store/snapshot.py`, `reference_data.py`)
- 연결: R-F20
- 상태: 완료
- DUR: 공공데이터포털 CSV(cp949, 약 87만 행)를 성분 규칙 단위로 중복 제거해 `data/dur/*.jsonl` + `manifest.json`(약 7만 행)으로 만든다.
- 참조 SQLite: Pickle은 허용 opcode만 있는지 검사한 뒤 읽는다(신뢰하지 않는 입력).

### D-15. 용어 매처 (`services/term_matcher.py`)
- 연결: R-F14
- 상태: 완료
- `TermMatcher[V]`: `pyahocorasick` 자동자로 사전 용어를 찾고 `matches`·`longest`·`terms_in`을 제공한다. 영문은 단어 경계 옵션을 쓴다. 근거 검색 개념, EMR 성분 매핑, DUR 이름, 참조 DB 질문 매칭이 같은 구현을 쓴다.

### D-16. 결정적 임상 계산 (`services/clinical_calculations.py`)
- 연결: R-F16
- 상태: 완료
- BMI·체표면적·Cockcroft-Gault CrCl·CKD-EPI 2021 eGFR(GFR 범주)을 계산하고 부족한 입력은 `calculation_input_needed`로 안내한다.

### D-17. 구조 규칙과 품질 도구
- 연결: R-N05
- 상태: 완료
- `tests/test_architecture.py`가 import 그래프로 의존 방향과 consumer 모듈의 금지 import를 검사한다.
- `uv` + ruff(E·F·W·I·B·UP) + pytest + mypy(`check_untyped_defs`). DB 테스트는 `AX_G_TEST_DATABASE_URL`이 있을 때만 실행한다.

### D-18. 배포 구성 (`Dockerfile`, `compose*.yaml`, `scripts/`)
- 연결: R-N07, R-N08, R-N15, R-F23, R-F32
- 상태: 완료
- `compose.yaml`: API, PostgreSQL(pgvector), TEI 임베딩, 말뭉치·DUR 적재 작업. `bridge-ai` 내부 네트워크와 Provider 전용 `ai-provider-egress`를 분리한다.
- `compose.redis.yaml`(공유 문맥·다중 워커), `compose.vllm.yaml`·`compose.sglang.yaml`(자체 호스팅 Provider), `compose.observability.yaml`(추적), `compose.consumer*.yaml`(D-31)을 겹쳐 쓴다. 절차는 [linux_docker_build.md](linux_docker_build.md).
- `.env`에는 비밀값만 둔다. 그 밖의 설정은 compose의 `${이름:-기본값}`이라 셸 값으로 바꾼다(`AI_TRACE_CONTENT` 기본 false 포함). 프로필 기본: `compose.yaml`(OpenAI) `capable`, 자체 모델 overlay `compact`.
- 사고 길이 상한용 SGLang 옵션 자리 `${SGLANG_LOGIT_PROCESSOR_FLAG:---log-level=info}`를 `start-deployment.sh`가 `AI_THINKING_BUDGET`이 있을 때만 `--enable-custom-logit-processor`로 채운다. 이 옵션은 요청의 처리기를 역직렬화하므로 SGLang은 호스트 포트 없이 내부망에만 둔다(승인 지점).
- 배포 압축 파일: `scripts/build-deployment.sh`(이미지·외부 이미지·임베딩 모델·compose를 한 `tar.gz`로) → `scripts/verify-deployment.sh`. GitHub Actions workflow는 두지 않는다(결과물을 올릴 수 없어 로컬 한 경로로 둔다). 커밋별 자동 생성은 D-25.
- `scripts/start-deployment.sh`: 모델별 권장값을 셸에 값이 없을 때만 채우고(L1-30B: 신원 문장, 반복 억제 1.05, 온도 0, `capable`, 요약·DUR 해설 사고 끔), 적용될 모델 프로필·샘플링·사고 끄는 작업을 출력한다. `--consumer`는 D-31.

### D-19. 프롬프트 데이터 계층 (`prompts/data_labels.py`, `prompts/clinical.py`)
- 연결: R-F23, R-F24
- 상태: 완료
- `prompt_data(value, labels)`: `korean`(기본)은 키·상태값을 한국어 이름으로(`korean_view`), `english`는 원래 키로 둔다. 둘 다 내부 식별자(`_DROP`)를 뺀다. API 응답 키는 바꾸지 않는다.
- 규칙 문구는 `⟪이름⟫` 표시자로 쓰고 `render_rule`이 표기 방식에 맞게 바꾼다(모르는 표시자는 `KeyError`). 규칙 문구에는 환자처럼 보이는 예시 수치를 두지 않는다(○○ 자리표시).
- `_prompt_summary`: 처방일 없는 처방을 `undated_prescriptions` 묶음으로 옮기고, 측정 시점 없는 혈당에 `timing_type: 기록 없음`을 넣는다. 저장 문맥은 바꾸지 않는다.

### D-20. DUR 표시 (`services/answer_review.py`의 `dur_notice`, `services/question_facts.py`의 `asks_only_for_dur`)
- 연결: R-F25
- 상태: 완료
- DUR 판정 결과(`medication_alerts`)를 고정 줄로 만든다: 경고마다 `• 유형(등급·조건): 제품 + 제품 — 사유 (비고)`, 경고 없음(처방이 있을 때만), 경고 없는 추가 예정 약, DUR 점검 제외 제품코드. 답변 끝(`done` 직전 `delta`)에 붙는다.
- 모델은 블록을 다시 나열하지 않는다(`_DUR_RULE`/`_DUR_RULE_CAPABLE`). 본문이 블록과 어긋나도 판정은 블록이다.
- DUR만 묻는 질문은 블록을 즉시 보내고, `capable`은 짧은 해설을 `[처방 점검 해설]` 제목으로 잇는다(자체 모델은 사고 없이).

### D-21. 문장 검증 (`services/answer_verification.py`)
- 연결: R-F27, R-N11
- 상태: 완료
- `build_facts(snapshot, *others)`: 이 요청의 자료에서 날짜·수치 집합, 측정 시점 없는 혈당 값, 처방일 없는 약 이름 조각을 만든다.
- `check_sentence(sentence, facts)` → 위반 종류 또는 `None`: `unsupported_date`(일까지 쓴 날짜), `unsupported_value`(임상 단위가 붙은 수치; 비교 기호·이상/미만, 기준·정상·범위 앞의 값, 계산한 차이, 일반 `%` 제외), `untimed_glucose_timing`, `borrowed_prescription_date`, `prescription_directive`. 결정적 정규식·집합 대조이며 모델을 부르지 않는다.
- `SentenceSplitter`: 줄바꿈 또는 문장부호 뒤 공백에서 끊는다(숫자 뒤 마침표는 끝이 아님, 600자 상한). 검증·전송 확정은 문장 단위이고, 화면용 조각 분할은 API 계층(D-24)이다.
- 첫 문장 재요청 판단에서 공백만 있는 줄은 문장으로 세지 않는다.
- 보정 근거: 2개 벤치마크 실행 179개 답변의 오탐을 제외 규칙으로 줄였다. 검사하지 않는 것: 판단의 적절성, 사실 누락, 근거 문단과 문장의 일치.

### D-22. 출시 게이트 (`benchmarks/gate.py`, `benchmarks/gates.json`, `benchmarks/run-benchmark.sh`)
- 연결: R-N12
- 상태: 완료(서버 실행 합격 2026-11-26)
- `measure(core_run, recommendation_run)`: 업무별 성공률, 요약·채팅 중요 EMR 값 언급률(문자열 대조 근사), 검증기를 통과한 잔여 위반(측정 시점 단정·처방일 차용·처방 지시), 고정·생략 안내 비율, 추천 자동 대조 일치율, 첫 글자 p90.
- `judge(metrics, gates)`: `block` 미달이면 불합격, `warn`은 표시. 측정 안 된 지표는 뺀다. 배치 스크립트가 `gate.json`에 남기고 불합격이면 종료 코드 3. 러너는 업무마다 `responses.jsonl`에 한 줄씩 추가한다.
- 기준 변경은 승인 대상(R-N12).

### D-23. 요약의 기록 블록 (`services/answer_review.py`의 `record_notice`)
- 연결: R-F29
- 상태: 완료
- 요약 스트림(`stream_summary_once`) 끝에 `\n\n[기록 — 진단·처방]` 블록을 붙인다. 줄: `• 진단: 이름(코드), …`, `• 처방: 약품명 1회 용량·1일 n회(처방일 YYYY-MM-DD 또는 처방일 기록 없음); …`. `recorded_none`이면 `기록 없음`, 키가 없으면 그 줄을 쓰지 않는다. 두 줄 모두 없으면 블록을 붙이지 않는다.
- 블록은 코드가 만들므로 문장 검증을 거치지 않는다. 요약 요청 문구는 목록을 다시 나열하지 말고 상태·변화를 쓰라고 한다.

### D-24. 스트림 출력 속도 조절 (`edge.py`의 `StreamPacing`·`_paced`)
- 연결: R-N14
- 상태: 완료
- 문제: 문장 검증 때문에 `delta`가 문장 단위로 몰려 "멈춤 → 한 문장"이 반복된다(표시 문제).
- 위치: 응답 전송 작업(`_stream`의 `events`). Provider 스트림은 별도 작업(`_pump`)이 큐로 넘기므로 전송 쪽이 기다려도 생성·검증은 계속된다. 서비스 계층은 바꾸지 않는다(검증 단위와 전송 단위 분리).
- 규칙: 조각 크기 `max(chunk_chars, ceil(len(text) / (1초 / interval)))`(한 텍스트 분할 1초 이하), 조각 사이 대기 `interval / (1 + 큐 항목 수)`, 첫 조각·마지막 조각 뒤 대기 없음, 공백뿐인 텍스트는 나누지 않음, 조각은 코드 포인트 슬라이스.
- `done`·`error`는 앞 텍스트를 다 보낸 뒤 나간다. `chunk_chars=0`이면 문장 단위 전송. 검증 전 토큰 전송과 SSE 형식 변경은 하지 않는다.

### D-25. 커밋별 배포 압축 파일 (`scripts/git-hooks/post-commit`, `scripts/build-commit-bundle.sh`, `scripts/install-git-hooks.sh`)
- 연결: R-N15
- 상태: 완료
- 배경: 배포 서버는 압축 파일만 받아 설치하고 외부 접근이 제한될 수 있으며, 결과물이 2.4GB 이상이라 GitHub에 올리지 않는다. 개발 PC에서 커밋마다 만들어 로컬에 둔다.
- 설치: `install-git-hooks.sh`가 `core.hooksPath=scripts/git-hooks`를 설정한다(PC마다 한 번).
- `post-commit`: 바뀐 파일이 배포 대상 경로에 없거나, `AX_G_SKIP_BUNDLE=1`이거나, rebase 중이면 아무것도 하지 않는다. 아니면 `build-commit-bundle.sh <SHA>`를 백그라운드로 띄우고 바로 끝난다.
- `build-commit-bundle.sh`: 임시 `git worktree`에서 `build-deployment.sh` 실행(미커밋 변경 제외), 결과 `dist/bundles/ax-g-ai-deploy-<arch>-<시각>-<SHA 12자>.tar.gz`와 `.sha256`. `verify-deployment.sh`(기본 켬) 통과 후에만 옮기고, `.lock`으로 하나만 빌드, 빌드 중 요청은 `.pending`에 최신 SHA만, 최신 `AX_G_BUNDLE_KEEP`(기본 3)개만 보관, 로그 `dist/bundles/build.log`.
- 업로드·서버 전송은 하지 않는다(사람이 옮긴다).

### D-26. API 프로필과 공용 HTTP 경계 (`config.py`, `runtime.py`, `edge.py`)
- 연결: R-F33, R-N18
- 상태: 완료
- `RuntimeSettings.api_profile: Literal["clinical", "consumer"]`(기본 `clinical`). `runtime.create_runtime_app`이 프로필에 맞는 앱 팩토리 하나만 조립한다.
- `consumer`에서 만들지 않는 것: `RawEmrPayloadMapper`, `ContextStore`, `ClinicalChatService`. `patient_context_redis_url`이 있으면 `ConfigurationError`.
- 설정 오류 시 fail-closed 앱은 `AX_G_API_PROFILE` 원문이 `consumer`면 `create_consumer_app()`(서비스 없음), 아니면 `create_app()`이다.
- import 분리는 consumer 모듈 쪽에서 보장한다: `adapters/__init__`의 다시 내보내기는 처음 접근할 때 불러오므로(PEP 562) OCR 어댑터만 써도 EMR 변환기가 import되지 않는다. 공용 규칙 엔진(`clinical_recommendation`·`emr_mapping`)은 DUR 점검기를 담는 스냅샷의 일부라 분리 대상이 아니다.
- `edge.py`: 요청 ID·실패 로그 미들웨어, 검증 오류 → `400 INVALID_REQUEST`(입력 없이 위치·유형만 로그), 도메인 예외 처리기, `/health`, `_stream`·`_pump`·`_paced`·`StreamPacing`·`_sse`·`ErrorBody`.
- 오류 코드(consumer 전용): `OcrUnavailableError` 503 `OCR_UNAVAILABLE`, `OcrFailedError` 502 `OCR_FAILED`, `PrescriptionNotReadableError` 422 `PRESCRIPTION_NOT_READABLE`.

### D-27. 일반 사용자 API (`consumer_api.py`)
- 연결: R-F34, R-F35, R-N17
- 상태: 완료
- `create_consumer_app(service, ocr, *, corpus, on_shutdown, stream_pacing, max_image_bytes)`: `edge`로 공통 부분을 설치하고 다음만 올린다.
  - `POST /v1/consumer/health-chat/stream` — `HealthChatRequestBody{question ≤2000, history ≤10 × {role: user|assistant, text ≤2000}}`(`extra="forbid"`).
  - `POST /v1/consumer/prescription-analysis/stream` — `PrescriptionAnalysisRequestBody{image_base64, age_years? 0~130, sex? male|female, pregnant? bool}`. base64 복호화 → 크기(`max_image_bytes`, 기본 10MB) → 서명 검사(JPEG `FF D8 FF`, PNG `89 50 4E 47`)를 거친 뒤에만 OCR로 넘긴다. 실패는 모두 400. JSON을 쓰는 이유: 의존성(python-multipart)을 늘리지 않는다.
  - `GET /health`, `GET /ready`(`{status, profile: "consumer", ai_provider, ocr: configured|not_configured, corpus, drug_info}`; `drug_info`는 데이터셋 ID·행 수, 없으면 `null`). 준비 판정은 AI 설정만 본다.
- SSE 형식은 임상과 같다. `meta`: 질의응답은 `evidence`, 처방전 분석은 `prescription`(D-29·D-34·D-35)과 `evidence`.
- OCR·DUR 대조·근거 검색 중 블로킹 호출은 스레드풀 또는 비동기 클라이언트로 부른다.
- 로그(R-N17): `consumer_prescription_analyzed medicines=n unmapped=n diseases=n alerts=n ocr_ms=n`처럼 건수와 시간만.

### D-28. 건강 질의응답 서비스 (`services/consumer_health.py`, `prompts/consumer.py`)
- 연결: R-F34, R-N17
- 상태: 완료(실제 모델 품질 P-R15)
- `ConsumerHealthService(provider, reference_lookup=None, *, evidence_limit, allow_general_knowledge, drug_info=None)`. 메서드: `find_evidence`(`search_evidence`), `stream_health_answer(question, history, evidence)`, `stream_prescription_explanation(analysis, evidence)`.
- 프롬프트(판 = 파일 SHA-256 앞 12자리): 쉬운 한국어, 진단·처방 변경 지시 금지(복용 변경은 의사·약사와 상의), 위급 증상이면 진료·119 안내, 근거를 쓰면 `[근거 n]`, `allow_general_knowledge=False`면 자료 밖 내용은 단정하지 않고 전문가 확인을 권함. 입력에는 이력·질문·근거·분석 결과만 싣는다.
- 답변은 공용 검증 스트림(D-32)을 쓴다: 앞부분 점검 → 문장 검증(`build_facts({}, 질문, 이력, 근거, 분석 결과)`) → 실패 시 고정 안내.
- 처방전 설명 끝에는 서버 블록 `prescription_notice(analysis)`(`[처방전 인식 결과]` — 약: 제품명(성분) — 용도, 확인되지 않은 코드 수, 상병: 코드(이름 또는 '이름 미확인'), 공개 데이터 출처 줄)와 `dur_notice`(D-20)를 붙인다. 블록은 검증 대상이 아니다.
- 작업 이름: `consumer_health_chat_stream`, `consumer_prescription_explanation_stream`.

### D-29. 처방전 분석 (`services/prescription.py`)
- 연결: R-F35, R-F36, R-F39, R-N06, R-N17
- 상태: 완료
- 입력: OCR 텍스트(요청 메모리에서만), DUR 점검기(`ClinicalRecommender.dur`, 없으면 `None`), 참조 조회기(출처 표시 전용이면 `None`), 공개 약 정보(D-34, 없으면 `None`), 선택 입력(나이·성별·임신).
- `extract_codes(text) → PrescriptionCodes(drug_codes, disease_codes)`(결정적):
  - 약: `(?<!\d)\d{9}(?!\d)` — 주민번호·전화번호·하이픈으로 끊긴 번호는 뽑히지 않는다. 등장 순서 유지, 중복 제거, 최대 30개.
  - 상병: `(?<![A-Z0-9])[A-Z]\d{2}(?:\.?\d{1,2})?(?![0-9A-Za-z])` — 소수점을 뺀 형태로 정규화(`E11.9` → `E119`), 최대 10개. 예전 `[A-Z]\d{3,4}`는 `I10` 같은 3자리 코드를 놓쳤다.
- `analyze(codes, dur, references, ..., drug_info=None) → PrescriptionAnalysis`(Pydantic):
  - `medicines[]`: DUR 제품표(`DurChecker.product`)에 있는 코드 → `{code, product_name, ingredient_name, source: "dur"}`. 참조 DB가 있으면 효능·주의사항을 덧붙이고, DUR 표에 없고 참조 DB에만 있으면 그 이름으로 넣는다. 공개 약 정보는 D-34.
  - `unmapped_codes[]`, `diseases[]{code, name|null}`, `medication_alerts`(DUR `check` — 나이·성별을 모르면 병용금기만), `sources[]`, `summary`(D-35).
  - 약·상병 코드가 하나도 없으면 `PrescriptionNotReadableError`.
- 근거 검색 질의: 인식한 성분명·상병명을 이어 붙인 문장(코드는 넣지 않는다).
- 하지 않는 것: 제품명 글자로 약을 추정(OCR 오인식이 다른 약으로 이어질 수 있음), e약은요에만 있는 코드를 약으로 확정(DUR 점검 대상이 아니므로 `unmapped_codes`), OCR 원문 보관·반환.

### D-30. OCR 경계 (`services/ports.py`의 `OcrClient`, `adapters/openai_ocr.py`, `adapters/ncp_ocr.py`, `config.py`)
- 연결: R-F35, R-F37
- 상태: 완료 · 운영 확인 남음(실제 OpenAI·NCP 호출과 인식률 P-R15)
- 포트: `async extract_text(image: bytes, image_format: Literal["jpg", "png"]) -> str`. 실패는 `OcrFailedError`(분류 문자열만), 빈 텍스트는 빈 문자열.
- 설정: `ocr_provider: Literal["none", "openai", "ncp_clova"] = "none"`, `ocr_url`, `ocr_secret`(SecretStr), `ocr_model`(기본 `gpt-5-mini`, 빈 값은 미설정), `ocr_timeout_seconds`(기본 30), `ocr_max_image_bytes`(기본 10MB). `ncp_clova`인데 URL·비밀값이 없으면 `ConfigurationError`. 코드 기본은 `none`, 배포 기본은 compose가 `openai`(D-31).
- `OpenAIOcrClient`(`openai.AsyncOpenAI`, `max_retries=0`): `ocr_url`이 있으면 API 기준 주소로 쓴다(OpenAI 호환 비전 엔진). 키는 `ocr_secret`, 없으면 `OPENAI_API_KEY`; 둘 다 없으면 `runtime`이 `ocr_unavailable provider=openai reason=no_api_key` 경고 후 클라이언트를 만들지 않는다. 호출은 Chat Completions(`system` 옮겨 적기 지시 + `image_url` data URL, `detail=high`, `store=False`) — 호환 엔진에서도 그대로 동작하게 하기 위해서다. 지시문: 보이는 글자를 그대로, 숫자·코드 교정·추측 금지, 설명 없이, 글자가 없으면 빈 출력. `finish_reason`이 `stop`이 아니면 `ocr_incomplete`, 거부면 `ocr_refused`. 로그 `ocr_usage provider=openai input_tokens output_tokens`(원문 없음).
- `NcpClovaOcrClient`(httpx `AsyncClient`): V2 General 요청(`X-OCR-SECRET` 헤더), `images[0].inferResult`가 `SUCCESS`가 아니거나 형식이 다르면 실패, `fields[].inferText`를 공백으로 이어 반환. 계약 근거는 예전 ai_health `app/services/vision/parser.py`. 재시도하지 않는다(업로드 1건 = 외부 호출 1건).
- `none`이면 API가 `OcrUnavailableError`(503)를 낸다. 이미지는 파일로 쓰지 않는다. 숫자 오인식 위험은 결정적 대조(D-29)로 막는다.

### D-31. 일반 사용자 배포 구성 (`compose.consumer.yaml`, `compose.consumer.sglang.yaml`, `compose.consumer.vllm.yaml`, `scripts/start-deployment.sh`)
- 연결: R-N16
- 상태: 완료(실제 서버 기동은 배포 승인 후)
- `compose.consumer.yaml`: 서비스 `ax-g-consumer` — 이미지 `${AX_G_AI_IMAGE}`, `AX_G_API_PROFILE=consumer`, 포트 `${AX_G_CONSUMER_BIND:-127.0.0.1}:${AX_G_CONSUMER_PORT:-8510}:8100`, `env_file` 없음. 비밀값은 이름으로만 넘긴다(`OPENAI_API_KEY`, `AX_G_OCR_SECRET`, DB URL의 `CORPUS_DB_PASSWORD`). Redis 값은 넘기지 않는다. OCR 기본 `AX_G_OCR_PROVIDER=${AX_G_OCR_PROVIDER:-openai}`, 자체 모델 overlay에서도 OCR은 OpenAI 키를 쓴다.
- 일회성 `drug-info-loader`(D-33)도 이 파일에 둔다(일반 사용자 프로필만 쓰므로 임상 단독 배포에 영향 없음). `ax-g-consumer`는 적재 작업(`corpus-loader`·`dur-loader`·`drug-info-loader`)이 끝난 뒤 기동한다.
- 네트워크: `consumer-ingress`(호스트 포트), `consumer-egress`(OpenAI·OCR), `consumer-inference`(internal; `embedding`·자체 모델 엔진에도 붙임), `consumer-data`(internal; `postgres`에도 붙임). 기존 `bridge-ai`·`ai-*`·`api-ingress`에는 붙이지 않는다.
- 자체 모델: `compose.consumer.sglang.yaml`·`compose.consumer.vllm.yaml`이 consumer의 Provider 값을 넣고, `start-deployment.sh --consumer`가 엔진에 맞는 파일을 함께 고른다.
- DB 읽기 전용 계정 분리는 승인 후 후속(P-R15).

### D-32. 공용 검증 답변 스트림 (`services/answer_stream.py`, `services/clinical_evidence.py`)
- 연결: R-F34, R-N18
- 상태: 완료
- 문장 검증·앞부분 점검·Provider 실패 분류·거절/대체 로그를 Provider만 받는 `VerifiedStream(provider)`와 모듈 함수(`provider_failure`)로 둔다. `ClinicalChatService`는 같은 이름의 메서드에서 위임만 한다(로그 문구·재요청·안내 정책 불변).
- 이유: 일반 사용자 답변도 같은 안전 장치를 지나야 하고, consumer가 임상 채팅 모듈을 import하지 않아야 한다.

### D-33. 공개 약·상병 데이터 저장 (`drug_info_store/`, PostgreSQL 스키마 `drug_info`)
- 연결: R-F38
- 상태: 완료 · 운영 확인 남음(실제 원본 3종 미적재, `data/drug_info`는 `.gitkeep`뿐 — P-R15)
- 흐름(DUR과 같음): 원본 폴더 `drug_info/`(저장소·이미지 제외) → `ax-g-ai-build-drug-info --input drug_info --output data/drug_info`(JSONL 스냅샷 + `manifest.json`, 형식 `ax-g-drug-info-snapshot/1`) → 이미지 `COPY data/drug_info` → `compose.consumer.yaml`의 `drug-info-loader`(`ax-g-ai-load-drug-info`)가 적재·활성화. 데이터셋 관리는 `pg_release.ReleaseTable`(스키마 `drug_info`, 표 `dataset`, 3개 보관).
- 원본 판별(헤더, 파일 이름 무관): 약가마스터 CSV(`품목기준코드`, `제품코드(개정후)`, `한글상품명`), 상병마스터 CSV(`상병기호`, `한글명`), e약은요 JSONL(API 항목 그대로). CSV는 UTF-8(BOM 허용) 먼저, 실패하면 cp949. 원천은 하나 이상이면 된다.
- 표: `product_item(product_code 9자리, item_seq, product_name)` — 9자리가 아닌 코드와 품목기준코드가 여럿인 모호한 코드는 제외하고 건수를 manifest `rejected`에. `easy_drug(item_seq, item_name, company, efficacy, usage, warning, precautions, interactions, side_effects, storage, updated)` — HTML 태그만 제거하고 문장은 고치지 않는다("임의 가공 금지"). `disease(code, name_ko, name_en)` — 대문자·점 없는 코드.
- 출처: manifest `sources`에 원천별 `{id, title, url, license, region}`, 데이터셋 행 `sources`(jsonb).
- e약은요 받기: `ax-g-ai-fetch-easy-drug --output drug_info/easy_drug.jsonl`. `MFDS_SERVICE_KEY`로 `https://apis.data.go.kr/1471000/DrbEasyDrugInfoService/getDrbEasyDrugList`(`type=json`, 100건씩)를 페이지 순서대로 받는다. 키는 출력·로그에 쓰지 않는다. 실호출은 운영자가 한다.
- 적재기는 스냅샷 manifest가 없으면 `drug_info snapshot not found; skipped`를 출력하고 0으로 끝난다. 마이그레이션 `drug_info_store/migrations/0001_initial.sql`. 환자 정보는 없다.

### D-34. 처방전 분석의 공개 약 정보 사용 (`services/drug_info.py`, `drug_info_store/reader.py`, `services/prescription.py`, `runtime.py`)
- 연결: R-F39
- 상태: 완료 · 운영 확인 남음(약가마스터 제품코드 ↔ DUR 제품코드 일치율 P-R15)
- `DrugInfo`(메모리, 읽기 전용): `leaflet(product_code) -> DrugLeaflet | None`(제품코드 → 품목기준코드 → e약은요), `disease(code) -> str | None`, 원천 메타데이터. consumer 조립에서 `AX_G_DRUG_INFO_ENABLED`(기본 true)이고 DB URL이 있으면 활성 데이터셋을 한 번 읽는다(`drug_info_loaded dataset_id product_item easy_drug disease`). 없거나 실패하면 `drug_info_unavailable reason=…` 후 `None`. 새 데이터셋은 consumer 재기동 때 반영한다.
- `analyze`: DUR 또는 참조 DB로 확정한 약마다 `DrugLeaflet`이 있으면 `efficacy`·`usage`·`precautions`(경고 + 주의사항)·`interactions`·`side_effects`와 `info_source="mfds_easy_drug"`; 없고 참조 DB가 허용됐을 때만 참조 DB(`info_source="reference"`). 상병명은 상병마스터 우선, 그다음 참조 DB. 사용한 원천을 `sources`에 넣는다. DUR 판정은 그대로다.
- Provider 입력(`compose_prescription_input`)에는 각 항목을 600자로 자른 값을, 검증 사실(`build_facts`)에는 같은 분석 사전을 그대로 쓴다.
- 지시문: 효능·사용법·주의사항은 입력에 있는 내용만 쉬운 말로 옮기고, 없는 용량·횟수를 만들지 않으며, 처방전·약사 지시가 우선이라고 안내한다.
- `/ready`에 `drug_info`(데이터셋 ID·행 수)를 보고한다(D-27).

### D-35. 처방전 요약 (`services/prescription.py`)
- 연결: R-F40
- 상태: 완료
- 선택지: (1) 답변 뒤 AI 요약 호출, (2) 서버가 데이터로 요약. (2)를 쓴다(사용자 결정 2026-12-01). AI 추가 호출은 지연·비용이 두 배이고, 요약 문장은 검증 대상이 아니라 본문에서 걸러진 내용이 다시 나올 수 있다. 데이터 요약은 결정적이고 출처가 있으며 `meta`로 첫 이벤트에 실린다.
- `PrescriptionSummary`: `items[{code, name, purpose}]`(`purpose` = e약은요 효능 첫 문장, 120자 상한, 없으면 `null`), `unmapped_count`, `alert_count`, `alert_types`(중복 제거). `meta.prescription.summary`로 보내고, 인식 결과 블록의 약 줄은 `• 약: 제품명 (성분) — 용도`.
- 건강 질의응답에는 요약을 붙이지 않는다.

### D-36. STT 경계 (`services/ports.py`의 `SpeechToTextClient`, `adapters/openai_stt.py`, `config.py`, `runtime.py`)
- 연결: R-F41, R-F44, R-N19
- 상태: 완료 · 운영 확인 남음(실제 OpenAI·GPU 서버 호출, P-R16)
- 포트: `async transcribe(audio: bytes, audio_format: AudioFormat, *, language: str | None, prompt: str | None) -> SpeechText`. `AudioFormat = Literal["webm", "ogg", "wav", "mp3", "m4a", "mp4", "flac"]`(OpenAI 전사 API가 받는 형식), `SpeechText(text: str, language: str | None)`. 실패는 `errors.SttFailedError(reason)`(분류 문자열만), 말이 없으면 빈 문자열. 구현은 음성을 저장하거나 로그에 남기지 않는다.
- 어댑터 하나로 두 엔진을 처리한다: `OpenAISpeechToTextClient(api_key, model, *, base_url=None, timeout_seconds)`. `openai.AsyncOpenAI(max_retries=0)`의 `audio.transcriptions.create(model, file=(f"audio.{format}", bytes, mime), language, prompt, response_format="json")`를 부른다. `openai`는 `base_url` 없음, `openai_compatible`은 `base_url=AX_G_STT_URL`, 키가 없으면 `"EMPTY"`(로컬 서버). 응답의 `text`만 읽고, `language`는 요청한 값을 돌려준다(n-note 어댑터는 응답에 없는 `languages` 속성을 읽어 항상 `None`이었다).
- 실패 분류: 시간 초과 `stt_timeout`, HTTP 상태 `stt_http_<code>`, 응답 형식 오류 `stt_invalid_response`, 그 밖 `stt_error`. 엔진 원문 오류는 응답·로그에 넣지 않는다.
- 설정(`config.py`): `stt_provider: Literal["none", "openai", "openai_compatible"] = "none"`, `stt_url`, `stt_secret`(SecretStr), `stt_model: str | None`(`openai`는 비면 `gpt-4o-transcribe`, `openai_compatible`은 필수 — 서버가 띄운 모델 이름), `stt_timeout_seconds`(기본 30), `stt_max_audio_bytes`(기본 10MB, 1KB~25MB), `stt_prompt`(D-39), `stt_require_local: bool = False`. 검사: `openai_compatible`인데 URL·모델이 없으면 `ConfigurationError`, `stt_require_local`인데 `openai`면 `ConfigurationError`(R-N19).
- 조립(`runtime.py`, clinical 프로필): `_stt_client(settings)` — `none`이면 `None`, `openai`인데 키(`AX_G_STT_SECRET` → `OPENAI_API_KEY`)가 없으면 `stt_unavailable provider=openai reason=no_api_key` 경고 후 `None`, 그 밖에는 클라이언트를 만들고 종료 시 닫는다. 로그 `api_profile ... stt=<provider|none>`.
- 근거: OCR 경계(D-30)의 `_openai_ocr_client`·`OcrClient`와 같은 모양. n-note `adapters/openai_stt.py`·`adapters/model_providers.py`(검토 문서: [n-note-main.md](../n-note-main.md) 3179·3004행)
- 대안과 선택 이유: (1) 예전 ai_health처럼 API 프로세스 안에서 faster-whisper 실행 — 모델 파일·GPU 의존성이 API 이미지에 들어가고 추론이 요청 처리와 자원을 다툰다. (2) 엔진별 어댑터 — 로컬 Whisper 서버(vLLM 등)가 같은 OpenAI 형식을 내므로 중복이다. OpenAI SDK 어댑터 하나 + `base_url` 교체를 쓴다. Provider(D-05)는 채팅용 Pydantic AI 경계라 재사용하지 않는다(키·주소·제한 시간이 다르다).

### D-37. 전사 API (`api.py`, `errors.py`, `services/speech.py`의 `decode_audio`)
- 연결: R-F42, R-N19, R-N20
- 상태: 완료
- 라우트: `POST /internal/v1/transcriptions`(clinical 프로필에만, STT가 꺼져 있어도 라우트는 있다 — Bridge가 404와 꺼짐을 구분하도록). JSON 응답, SSE 아님.
- 요청 `TranscriptionRequestBody`(추가 필드 금지): `audio_base64: NonBlankText`, `audio_format: AudioFormat`, `language: str = "ko"`(소문자 2자). 환자 ID를 받지 않고 환자 문맥 저장소를 읽지 않는다.
- 응답 `TranscriptionBody`: `text`(비식별화한 전사문, D-42), `language`, `provider`(`openai`·`openai_compatible`), `model`, `removed_segments: int`, `redaction_count: int`.
- 처리 순서: STT 클라이언트 없음 → `SttUnavailableError` → `503 STT_UNAVAILABLE` / base64 길이로 복호화 크기를 먼저 추정해 상한 초과면 복호화하지 않고 400 / `base64.b64decode(validate=True)` / 크기 상한 / 형식 서명 확인(`webm` `1A45DFA3`, `ogg` `OggS`, `wav` `RIFF`+`WAVE`, `flac` `fLaC`, `mp3` `ID3` 또는 프레임 동기 `0xFFE`, `mp4`·`m4a` 4~8바이트 `ftyp`) → 실패는 `InvalidAudioError` → `400 INVALID_AUDIO` / STT 호출(`SttFailedError` → `502 STT_FAILED`) / 정리(D-38) / 빈 결과 → `SpeechNotRecognizedError` → `422 SPEECH_NOT_RECOGNIZED` / 비식별화(D-42).
- `/ready`의 `ReadinessBody`에 `stt: Literal["disabled", "configured"]`를 추가한다. `status` 판정에는 넣지 않는다(R-N20).
- JSON base64를 쓰는 이유: 처방전 이미지(D-27)와 같은 방식이고 multipart 파싱용 새 패키지가 필요 없다. 크기는 약 1.33배가 된다. Bridge가 multipart를 원하면 요구사항부터 바꾼다(요구사항 6절 확인 필요).
- 하지 않는 것: 전사문으로 채팅·추천 호출, 전사문을 환자 문맥에 저장, 비식별화 전 전사문 반환, 키보드 질문 비식별화.

### D-38. 전사문 정리 (`services/speech.py`)
- 연결: R-F43
- 상태: 완료
- `clean_transcript(text: str) -> CleanedTranscript(text: str, removed: int)`(결정적, 외부 호출 없음).
- 문장 나누기: `.?!。` 뒤 공백, 줄바꿈. 비교 키: 공백·문장부호를 지운 문장.
- 환각 문구: 비교 키 **전체**가 목록의 정규식과 `fullmatch`일 때만 그 문장을 지운다. 목록에는 앞뒤 `.*`로 흔한 단어를 감싸는 패턴을 두지 않는다. 기본 목록: `(끝까지)?시청해(주셔서|줘서)(정말)?(감사합니다|고맙습니다)`, `구독(과|하고)?좋아요(와|랑)?(알림설정)?(부탁드립니다|부탁드려요|눌러주세요)`, `(MBC|KBS|SBS|YTN|JTBC|MBN)뉴스[가-힣]{2,4}(입니다|기자입니다)`, `자막(제공|제작)(및광고)?[가-힣A-Za-z]*`, `다음(영상|시간)에?(서)?(또)?(만나요|뵙겠습니다)`.
- 반복 루프: 같은 비교 키 문장이 3회 이상 연속이면 하나만, 같은 단어가 6회 이상 연속이면 하나만 남긴다.
- 그 밖에는 글자를 바꾸지 않는다(약품명·숫자·단위 교정 없음 — 교정은 의사 확인 단계에서 한다). 남은 문장은 원래 구분자로 다시 잇는다.
- n-note 필터(`HallucinationFilter`)와 다른 점: `.*(구독|좋아요|알림설정).*(부탁|눌러).*`·`.*자막.*`처럼 넓은 패턴을 쓰지 않는다. 마침표 없는 발화 한 문장에 "좋아요"와 "부탁"이 함께 있으면 전체가 지워지는 것을 확인했다(요구사항 R-F43 수용 기준의 두 문장).

### D-39. STT 문맥 힌트 (`prompts/speech.py`, `config.py`)
- 연결: R-F44
- 상태: 완료
- `DEFAULT_STT_PROMPT`: "의료진의 임상 질문입니다."와 자주 쓰는 검사 약어(eGFR, CrCl, HbA1c, BUN, AST, ALT, INR, CBC 등)·약품 성분명 목록. 환자 정보·EMR 값은 넣지 않는다. 버전 문자열(`STT_PROMPT_VERSION`)을 두어 `stt_usage` 로그와 평가 결과에 남긴다.
- `AX_G_STT_PROMPT`로 바꾼다. 길이 상한 200자(가정 — Whisper 프롬프트는 약 224토큰까지만 쓰고 앞부분부터 버린다). 넘으면 `ConfigurationError`.
- 목록 구성(어떤 성분명을 넣을지)은 STT 평가(P-R16) 결과로 정한다. 초기 목록은 말뭉치 용량 규칙 약 목록(`/internal/v1/clinical-recommendations/findings`의 약 목록)에서 고른다(가정).

### D-40. 음성 전처리 — 보류
- 연결: R-F45
- 상태: 보류(사용자 결정 2026-12-03)
- 질문: 로컬 Whisper에 전처리가 꼭 필요한가, 후처리로 되지 않는가.
- 판단: 전처리는 두 가지 일을 한다. (1) 형식 변환 — 로컬 서버가 브라우저 녹음(`webm`/opus)을 디코딩하지 못하면 전사 자체가 실패하므로 후처리로 대신할 수 없다. 그러나 이 API가 할 필요는 없다. GPU 서버의 Whisper 서버가 ffmpeg로 디코딩하거나, Bridge가 `wav`·`ogg`로 녹음하면 된다. (2) 무음 걸러내기 — Whisper는 무음에서 방송 자막 문구를 지어낸다. 알려진 문구는 후처리(D-38)가 지우고, 그 밖의 지어낸 문장은 의사가 확인 단계에서 지운다. 의사 질의는 버튼을 누르고 말하는 짧은 녹음이라 완전한 무음 클립은 드물다.
- 그래서 이 API에는 전처리를 넣지 않는다(새 패키지 `av`·`numpy` 불필요). GPU 서버에서 `webm` 전사가 실패하거나, STT 평가(P-R16)에서 무음 환각이 문제가 되면 다시 연다. 재개할 때의 설계: 같은 포트를 구현하는 감싸기, 디코딩 길이 상한은 프레임마다 검사(n-note `decode_to_pcm`은 전부 디코딩한 뒤 검사해 상한이 메모리를 막지 못했다), 짧은 발화를 무음으로 판정하지 않는 말소리 기준.

### D-41. 음성 입력 배포 설정 (`compose.yaml`, `.env.example`, `docs/linux_docker_build.md`)
- 연결: R-F41, R-N19
- 상태: 완료 · 운영 확인 남음(실제 OpenAI·GPU 서버 호출, P-R16)
- 배치(사용자 결정 2026-12-03): OpenAI STT는 GPU 없는 API 서버에서 그대로 쓴다. 로컬 Whisper는 별도 GPU 서버에서 운영자가 띄우며, 이 저장소의 compose는 그 서버를 만들지 않는다(개발 PC에는 GPU가 없다).
- `compose.yaml`의 `ax-g-ai` 서비스 `environment`에 `AX_G_STT_PROVIDER: ${AX_G_STT_PROVIDER:-none}`, `AX_G_STT_URL`·`AX_G_STT_MODEL`·`AX_G_STT_REQUIRE_LOCAL`(`${이름:-}`, 빈 값은 미설정)을 둔다(D-18 관례: 설정은 셸 값, 비밀값만 `.env`). 키(`AX_G_STT_SECRET`)는 `.env`에만 둔다.
- OpenAI: `AX_G_STT_PROVIDER=openai`, 키는 `AX_G_STT_SECRET` 또는 기존 `OPENAI_API_KEY`. 호출은 기존 `ai-provider-egress` 네트워크로 나간다.
- 로컬 Whisper: `AX_G_STT_PROVIDER=openai_compatible`, `AX_G_STT_URL=http://<GPU 서버>:<포트>/v1`, `AX_G_STT_MODEL=<서버가 띄운 모델 이름>`, 필요하면 `AX_G_STT_REQUIRE_LOCAL=true`. 다른 호스트로 나가는 호출도 `ai-provider-egress`(internal 아님)를 쓴다. GPU 서버 포트는 API 서버에서만 닿게 방화벽으로 막는다(운영자).
- 끄기·되돌리기: `AX_G_STT_PROVIDER=none` 후 `ax-g-ai` 재기동(Two-way).

### D-42. 전사문 비식별화 (`services/speech.py`)
- 연결: R-F46, R-N19
- 상태: 완료
- 범위: 음성 경로의 전사문만(사용자 결정 2026-12-03). 키보드 질문과 기존 채팅·추천 API의 `question`은 바꾸지 않는다.
- `redact_transcript(text: str) -> RedactedTranscript(text: str, count: int)`(결정적, 외부 호출 없음). 순서: 정리(D-38) 뒤에 실행한다.
- 규칙(n-note `TranscriptRedactor`를 기반으로 오탐을 줄여 옮김):
  - `[주민등록번호]`: 6자리-7자리(뒤 첫 자리 1~4), 하이픈 선택.
  - `[이메일]`: 일반 이메일 형식.
  - `[전화번호]`: `01x`·지역번호로 시작하는 9~11자리(하이픈·공백 허용), 한글로 읽은 번호(`공일공 …`, 숫자 단어 10~11개).
  - `[등록번호]`: 이름표(`환자번호`·`등록번호`·`병록번호`·`차트번호`·`MRN`) 뒤 4자 이상 영숫자. 이름표는 남긴다.
  - `[생년월일]`: 이름표(`생년월일`) 뒤 날짜(`YYYY-MM-DD`·`YYYY년 M월 D일`·6자리).
  - `[이름]`: 이름표(`성함`·`성명`·`환자 이름`·`환자명`·`보호자 이름`·`보호자명`) 뒤 성씨로 시작하는 2~3자, 그리고 성씨로 시작하는 2~3자 뒤에 `님`·`씨`가 붙은 말. 호칭·직함 목록(`선생`·`교수`·`박사`·`원장`·`과장`·`주임`·`전공의`·`전문의`·`인턴`·`고객`·`기사` 등)은 제외한다.
- n-note와 다른 점: 이름표에서 단독 `이름`을 뺀다("성분 이름은 심바스타틴"에서 성씨 `심`으로 시작하는 약품명이 지워지는 오탐). 자리표시자는 n-note의 `[[PERSON_1]]` 대신 의사가 화면에서 바로 읽을 수 있는 한국어 `[이름]` 등으로 한다. 로컬 NER은 새 패키지가 필요해 쓰지 않는다.
- 한계: 문맥 없이 말한 이름("철수가 열이 나요")은 가리지 못한다. 의사가 전사문을 확인하는 단계가 마지막 방어선이다.
- 예외가 나면 전사문을 돌려주지 않는다(`SttFailedError("stt_redaction_failed")` → 502). 덜 가린 텍스트가 나가지 않게 한다.

## 4. 주요 흐름

### 4.1 추천 의견 (`POST /internal/v1/clinical-recommendations/stream`)

```mermaid
sequenceDiagram
    autonumber
    participant B as Bridge
    participant A as api.py
    participant S as ContextStore
    participant G as clinical_grounding
    participant X as 스냅샷(규칙·근거·DUR)
    participant P as Provider
    B->>A: patient_id, clinical_note?, findings?, question?, dose_drugs?
    A->>S: get(patient_id)
    S-->>A: 문맥 (없으면 404)
    A->>G: 준비 요청
    par 동시 실행
        G->>P: 메모 소견 추출(알려진 키만)
    and
        G->>X: 근거 문단 검색
    end
    G->>G: 소견 병합(명시 > 메모 > 질문), 충돌 분리
    G->>X: 규칙 3값 평가 · 용량 계산 · DUR 점검
    G-->>A: assessment + evidence + Provider 입력
    A->>P: 판정 결과·근거로 의견 문장 생성
    P-->>A: delta 스트림
    A->>A: 앞부분 점검 · 문장 검증(통과 문장만)
    A-->>B: SSE meta(assessment·evidence) / delta(조각) … / DUR 점검 블록 / done
```

환자 준비·채팅 흐름은 [current_architecture.md](current_architecture.md)의 데이터 파이프라인 절에 있다.

### 4.2 처방전 분석 (`POST /v1/consumer/prescription-analysis/stream`)

```text
앱 백엔드 → base64 복호화·크기·서명 검사(400) → OCR 포트(503/502, 이미지 저장 없음)
        → extract_codes(결정적) → DUR 제품표·참조 DB 대조 → (코드 없으면 422)
        → DUR check → 공개 약 정보(e약은요·상병마스터) → 요약(데이터)
        → 근거 검색(성분명·상병명) → Provider(분석 결과 + 근거만, OCR 원문 없음)
        → 앞부분 점검·문장 검증 → SSE meta(prescription{…, summary, sources}·evidence) / delta … / [처방전 인식 결과] / [처방 점검 — DUR] / done
```

### 4.3 의료진 음성 질의 (`POST /internal/v1/transcriptions`)

```text
의사 녹음(Bridge 화면) → Bridge → base64·크기·형식 서명 검사(400) → STT 꺼짐이면 503
        → STT 포트(OpenAI 또는 로컬 Whisper, 문맥 힌트 D-39, 실패 502, 음성 저장 없음)
        → 전사문 정리 D-38(결정적, 빈 결과 422) → 비식별화 D-42([이름] 등) → JSON {text, removed_segments, redaction_count, …}
Bridge 화면: 전사문 표시 → 의사가 확인·수정 → 기존 clinical-chat / clinical-recommendations에 question으로 호출
```

### 4.4 데이터 갱신

```text
YAML 원천      → build_corpus.py           → text_data/corpus/*.jsonl → ax-g-ai-load-corpus    → corpus 릴리스
DUR CSV        → ax-g-ai-build-dur         → data/dur                 → ax-g-ai-load-dur       → dur 데이터셋
공개 약·상병   → ax-g-ai-build-drug-info   → data/drug_info           → ax-g-ai-load-drug-info → drug_info 데이터셋
(모두 비활성 적재 → 검증 → 활성 전환)
실행 중 API: LiveCorpus가 말뭉치·DUR 활성 ID 변화를 감지 → 새 스냅샷 전체 생성 → 교체. drug_info는 consumer 재기동 때 반영
롤백: 이전 버전을 --activate (DUR·drug_info) / 이전 릴리스 활성화 (말뭉치)
```

## 5. 결정적·확률적 경계

| 영역 | 처리 | 모델 출력의 영향 |
|---|---|---|
| PHI 제거, 환자 대조 | 코드 | 없음 |
| 인용 게이트, 출처 필터·정렬 | 코드 | 없음 |
| 규칙 평가, 용량 계산, DUR, 질문 사실, 임상 계산 | 코드 | 없음. 모델은 결과를 받아 문장으로 쓴다 |
| 메모 소견 추출 | LLM | 알려진 키만 허용, 명시 `findings` 우선, 결과는 `findings_used`로 공개 |
| 근거 검색 | 어휘 + 벡터 | 하한 미만은 인용하지 않음 |
| DUR·기록·인식 결과 블록, 처방전 요약 | 코드(고정 블록·데이터) | 없음 |
| 프롬프트 데이터 빈칸(처방일·측정 시점) | 코드가 명시 | 빈칸을 추측으로 채울 여지를 줄임 |
| 처방전 OCR | 외부 비전 모델 또는 OCR | 코드 추출·대조·DUR은 코드(D-29). 오인식은 `unmapped_codes`로 드러나며 이름으로 추정하지 않는다 |
| 음성 전사 | OpenAI 또는 로컬 Whisper(확률적) + 입력 검사·전사문 정리·비식별화(코드) | 전사문은 입력 초안이다. 판정·답변에는 의사가 확인한 `question`만 들어가며, 그 뒤는 기존 결정적 경로를 그대로 탄다. 품질은 STT 평가(P-R16) |
| 답변 문장(임상·일반 사용자) | LLM | 앞부분 점검(D-06)과 문장 검증(D-21)을 통과한 문장만 나간다. 임상은 출시 게이트(D-22), 일반 사용자 품질 기준은 확인 필요 |

## 6. 관측성

- 요청마다 `X-Request-ID`, 실패 시 오류 코드와 Provider 실패 분류를 로그에 남긴다. 질문·EMR·답변·OCR 원문은 쓰지 않는다.
- 근거는 ID와 미검수 개수만, 규칙·DUR은 건수만 쓴다.
- 음성 전사: `stt_usage provider model prompt_version audio_bytes duration_ms chars removed_segments redactions`, `stt_failed reason`, `stt_no_speech`, `stt_unavailable`. 음성·전사문은 로그·추적 본문(`AI_TRACE_CONTENT`와 무관하게)에 쓰지 않는다.
- Provider 사용량: `provider_usage`. OCR 사용량: `ocr_usage`. 처방전 분석: `consumer_prescription_analyzed`. 데이터 상태: `drug_info_loaded`·`drug_info_unavailable`·`ocr_unavailable`.
- 답변 품질 사건: `answer_verified`, `provider_answer_rejected`, `provider_answer_fallback`, `dur_commentary_skipped`, `server_answer kind=dur_only`, `provider_thinking_exhausted`. 집계 명령은 [linux_docker_build.md](linux_docker_build.md).
- 근거 노출 기록(`evidence_exposure`)과 검수 피드백(`review_feedback`)은 스키마만 있고 기록 경로는 없다(구현 계획서 후속 제안).

## 7. R → D 매핑

| R-ID | D-ID |
|---|---|
| R-F01 | D-01, D-03, D-04, D-06 |
| R-F02 | D-03, D-04 |
| R-F03 | D-03 |
| R-F04 | D-04 |
| R-F05 | D-01, D-06, D-07 |
| R-F06 | D-01, D-06 |
| R-F07 | D-08 |
| R-F08 | D-08, D-13 |
| R-F09 | D-02, D-08 |
| R-F10 | D-07, D-10 |
| R-F11 | D-01, D-10 |
| R-F12 | D-11 |
| R-F13 | D-12 |
| R-F14 | D-12, D-15 |
| R-F15 | D-07 |
| R-F16 | D-16 |
| R-F17 | D-10 |
| R-F18 | D-09, D-13 |
| R-F19 | D-13 |
| R-F20 | D-14 |
| R-F21 | D-05 |
| R-F22 | D-01 |
| R-F23 | D-05, D-18, D-19 |
| R-F24 | D-19 |
| R-F25 | D-07, D-20 |
| R-F26 | D-06 |
| R-F27 | D-06, D-21 |
| R-F28 | D-07 |
| R-F29 | D-06, D-23 |
| R-F30 | D-02, D-10 |
| R-F31 | D-05 |
| R-F32 | D-05, D-18 |
| R-F33 | D-02, D-26 |
| R-F34 | D-27, D-28, D-32 |
| R-F35 | D-27, D-29, D-30 |
| R-F36 | D-29 |
| R-F37 | D-02, D-30 |
| R-F38 | D-33 |
| R-F39 | D-29, D-34 |
| R-F40 | D-35 |
| R-F41 | D-02, D-36, D-41 |
| R-F42 | D-37 |
| R-F43 | D-38 |
| R-F44 | D-36, D-39 |
| R-F45 | D-40 |
| R-F46 | D-42 |
| R-N01 | D-01, D-05 |
| R-N02 | D-01 |
| R-N03 | D-02 |
| R-N04 | D-02, D-04 |
| R-N05 | D-17 |
| R-N06 | D-07, D-10, D-11, D-12, D-29 |
| R-N07 | D-08, D-18 |
| R-N08 | D-18 |
| R-N09 | D-08, D-10 |
| R-N10 | D-01, D-05 |
| R-N11 | D-06, D-21 |
| R-N12 | D-22 |
| R-N13 | D-05 |
| R-N14 | D-01, D-02, D-24 |
| R-N15 | D-18, D-25 |
| R-N16 | D-31 |
| R-N17 | D-27, D-28, D-29 |
| R-N18 | D-26, D-32 |
| R-N19 | D-36, D-37, D-41, D-42 |
| R-N20 | D-17, D-37 |

## 8. 가정, 확인 필요, 승인 지점

- 가정: Bridge가 인증·인가와 같은 환자 준비 요청의 직렬화를 맡는다(D-01, D-04). 앱 백엔드가 consumer 사용자 인증·요청 제한·이력 관리를 맡는다(D-27).
- 확인 필요(임상): DUR 별칭·염 단어·제외 단어와 노인 기준 나이(D-12), 생성 문장 평가 기준, 문장 검증 오탐·미탐률(D-21), `capable`의 OpenAI 경로 품질(D-06), Bridge의 조각 단위 `delta`·200 고정 안내 처리(D-01, D-24).
- 확인 필요(consumer): OCR 인식률과 OpenAI 데이터 보관 조건(D-30), 일반 지식 허용 정책(D-28), 약가마스터 제품코드 ↔ DUR 제품코드 일치율(D-34), 답변·OCR 평가셋.
- 가정(음성): Bridge가 녹음·전사문 확인·수정을 맡는다(D-37). 로컬 Whisper 서버가 OpenAI 전사 API 형식을 낸다(D-36). 문맥 힌트 200자, 크기 10MB 기본값(D-36, D-39).
- 확인 필요(음성): `consumer` 음성 입력, multipart 요구 여부(D-37), GPU 서버의 Whisper 서버 종류·모델·`webm` 지원(D-40, D-41), STT 평가셋·합격 기준(P-R16).
- 결정(음성, 2026-12-03): OpenAI 음성 전송은 선택 기능으로 구현 우선(켜면 One-way, 끄기는 Two-way), 전사문 비식별화는 음성 경로만(D-42), 전처리 보류(D-40), 로컬 Whisper는 별도 GPU 서버(D-41).
- 승인 지점: STT 비용(D-41), 출시 게이트 기준 완화(D-22), 실제 PHI의 외부 Provider 전송(D-05, One-way), 운영 전환 시 API 인증·감사·Redis TLS(D-01, D-04), 스키마 마이그레이션 추가(D-13, One-way — 백업 후 적용), SGLang 사용자 처리기 옵션(D-18), OCR 엔진 변경(D-30, One-way — 보낸 이미지는 되돌릴 수 없음), consumer 호스트 포트 공개·인증·TLS와 DB 읽기 전용 계정(D-31, Two-way).
