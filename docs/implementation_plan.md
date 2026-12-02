# AX-G AI 구현 계획서

> 기준: 2026-12-02, 커밋 `25af6cf`. 요구사항(`R-*`)은 [requirements.md](requirements.md), 설계 결정(`D-*`)은 [software_design.md](software_design.md)를 따른다.
> 2절은 구현이 끝난 Step(`P-01`~`P-46`)을 의존성 순서로 정리한 것이고(완료일은 git 이력·작업 기록 기준), 3절은 남은 작업(`P-R*`)이다.
> P-ID는 코드 주석이 참조하므로 바꾸지 않는다.
>
> **변경 절차**: 구현을 추가·변경할 때는 ① `requirements.md` → ② `software_design.md` → ③ 이 문서를 먼저 고치고,
> 그다음 코드·테스트를 바꾼 뒤 Step의 상태와 5절 검증 결과를 갱신한다.

## 0. 현황 요약

| 상태 | Step |
|---|---|
| **완료** | P-01~P-51, P-53(음성 입력은 2026-12-03), P-R01(mypy 정리), P-R07(검사값 추이 변수), P-R09(문서 불일치 정리), P-R10(배포 후 검증, 게이트 합격) |
| **완료 · 운영 확인 남음** | P-48·P-51(실제 OpenAI·GPU 서버 STT 호출·인식 품질 — P-R16), P-41(OpenAI OCR 실제 호출·인식률), P-42·P-43·P-44(공개 약 원본 미적재·코드 일치율), P-30(사고 길이 상한 효과) — 남은 일은 P-R14·P-R15·P-R16 |
| **진행 중** | P-R14(추천 지연 실험 — 1·2단계 완료, 3단계 부분), P-R13(속도 개선 후보 — 사고 길이 상한은 P-30으로 구현) |
| **미착수(외부 입력 대기)** | P-R02 약사 검토, P-R03 공고 원문, P-R04 원본 파일, P-R05 의료진 검수, P-R06 병원 코드표, P-R08 평가 기준, P-R11 Bridge 공유, P-R12 OpenAI 키·비용, P-R15 승인·원본, P-R16 STT 평가셋 |
| **보류** | P-52 음성 전처리(3.4절, 재개 조건은 D-40) |

검증 현황(2026-12-03, 음성 입력 후): `pytest` 434 통과·23 건너뜀(Redis·DB 없음), `ruff check src tests benchmarks` 오류 0, `mypy` 오류 0(78개 파일), `docker compose -f compose.yaml config` 통과.

## 1. 파일별 구현 범위

| 영역 | 실제 경로 | 내용 |
|---|---|---|
| 진입·조립 | `src/ax_g_ai/api.py`, `consumer_api.py`, `edge.py`, `runtime.py`, `config.py`, `errors.py` | 프로필별 라우트·응답 모델, 공용 미들웨어·오류·SSE(속도 조절), 설정 검증, 의존성 조립 |
| PHI 경계 | `adapters/main_bridge.py`, `services/deidentified_snapshot.py` | 허용 목록 변환, 식별자 제거 |
| Provider | `services/ports.py`, `adapters/openai.py`, `adapters/provider.py`, `adapters/telemetry.py` | Provider 포트, Pydantic AI 구현, 추적 |
| 문맥 저장소 | `services/patient_context_store.py`, `adapters/redis_context_store.py` | 메모리·Redis |
| 답변 생성·안전 장치 | `services/clinical_chat.py`, `answer_stream.py`, `answer_review.py`, `answer_verification.py`, `prompts/clinical.py`, `prompts/data_labels.py` | 요청 조립, 공용 검증 스트림, 앞부분 점검·서버 블록, 문장 검증, 프롬프트 |
| 근거·조립 | `services/clinical_evidence.py`, `clinical_grounding.py`, `question_facts.py`, `term_matcher.py`, `corpus/` | 근거 인용, 요청별 조립, 질문 사실, 용어 매칭, 인용 게이트 |
| 추천·용량 | `services/clinical_recommendation/`, `emr_mapping.py`, `clinical_corpus.py`, `clinical_dosing.py`, `clinical_calculations.py` | 2·3단계 평가, 사실 매핑, 계산 |
| DUR | `services/dur_check.py`, `dur_store/` | 점검, 스냅샷 빌드·적재·읽기 |
| 말뭉치 저장소 | `corpus_store/`, `pg_release.py`, `services/corpus_snapshot.py` | 적재, 하이브리드 검색, 라이브 교체, 마이그레이션 |
| 참조 DB | `reference_data.py`, `adapters/sqlite_reference_lookup.py` | Pickle → SQLite, 질문 참조 |
| 일반 사용자 | `services/consumer_health.py`, `prescription.py`, `drug_info.py`, `prompts/consumer.py`, `adapters/openai_ocr.py`, `adapters/ncp_ocr.py` | 건강 질의응답, 처방전 분석·요약, 공개 약 정보, OCR |
| 공개 약 데이터 | `drug_info_store/`(fetch·snapshot·loader·reader·migrations), `data/drug_info/` | e약은요 받기, 스냅샷 빌드, 적재, 읽기 |
| 벤치마크·게이트 | `benchmarks/`(runner·streaming·gate·gates.json·run-benchmark.sh) | 합성 EMR SSE 실행, 자동 대조, 출시 게이트 |
| 음성 입력 | `services/ports.py`, `services/speech.py`, `adapters/openai_stt.py`, `prompts/speech.py`, `config.py`, `runtime.py`, `api.py`, `errors.py`, `compose.yaml`, `.env.example` | STT 경계·전사 API·전사문 정리·비식별화·문맥 힌트·배포 설정(P-47~P-51, P-53, P-52 보류) |
| 배포 | `Dockerfile`, `compose.yaml`, `compose.redis.yaml`, `compose.vllm.yaml`, `compose.sglang.yaml`, `compose.observability.yaml`, `compose.consumer*.yaml`, `scripts/` | 이미지·구성·배포·커밋별 압축 파일 |
| 테스트 | `tests/`(공통 SSE 도우미 `tests/sse.py`) | 단위·API·구조·DB(선택)·벤치마크·수동 |

## 2. 완료된 Step

### 2.1 기반 (P-01~P-15)

#### P-01. 프로젝트 골격, 구조 규칙, 품질 도구 — 완료
- 연결: R-N05 / D-17
- 작업 및 변경 파일: `pyproject.toml`(uv, ruff·pytest·mypy, 콘솔 스크립트), `tests/test_architecture.py`
- 완료 조건: 의존 방향 위반 시 테스트 실패, ruff 오류 없음
- 검증: `uv run pytest tests/test_architecture.py`, `uv run ruff check`
- 완료: 2026-09-16 골격, 2026-11-18 도구 정리

#### P-02. 설정 검증과 의존성 조립 — 완료
- 연결: R-F09, R-F21, R-N03, R-N04 / D-02, D-05
- 작업 및 변경 파일: `config.py`, `runtime.py`(fail-closed 앱, 선택 의존성 대체, 기동 대기)
- 선행 의존성: P-01
- 완료 조건: 잘못된 설정 → 오류만 응답, 필드명·사유만 로그. DB·Redis 미연결 시 대체 동작
- 검증: `uv run pytest tests/test_config.py tests/test_runtime.py tests/test_runtime_authentication.py`
- 완료: 2026-10-29, 2026-11-18

#### P-03. PHI 경계 매퍼 — 완료
- 연결: R-F01, R-F02, R-F03 / D-03
- 작업 및 변경 파일: `adapters/main_bridge.py`, `services/deidentified_snapshot.py`
- 선행 의존성: P-01
- 완료 조건: 식별자 키 재귀 제거, 환자 ID 불일치 예외
- 검증: `uv run pytest tests/adapters/test_main_bridge.py`
- 완료: 2026-09-30, 2026-10-26

#### P-04. 환자 문맥 저장소 — 완료
- 연결: R-F01, R-F02, R-F04, R-N04 / D-04
- 작업 및 변경 파일: `services/patient_context_store.py`, `adapters/redis_context_store.py`
- 선행 의존성: P-03
- 완료 조건: TTL·최대 개수, Redis 키 SHA-256, 기동 재시도, 기동 후 실패 → `EMR_UNAVAILABLE`
- 검증: `uv run pytest tests/adapters/test_redis_context_store.py`(Redis 없으면 일부 건너뜀)
- 완료: 2026-11-11

#### P-05. 결정적 임상 계산 — 완료
- 연결: R-F16 / D-16
- 작업 및 변경 파일: `services/clinical_calculations.py`
- 선행 의존성: P-03
- 완료 조건: BMI·BSA·CrCl·eGFR(CKD-EPI 2021)과 부족 입력 안내
- 검증: `uv run pytest tests/services/test_clinical_calculations.py`

#### P-06. Provider 어댑터와 요약·채팅 서비스 — 완료
- 연결: R-F01, R-F05, R-F06, R-F21, R-N01 / D-05, D-06
- 작업 및 변경 파일: `services/ports.py`, `adapters/openai.py`, `adapters/provider.py`, `services/clinical_chat.py`, `prompts/clinical.py`
- 선행 의존성: P-02, P-03
- 완료 조건: Responses·Chat Completions 스트림, 연결 풀·재시도, 자격 증명 격리
- 검증: `uv run pytest tests/adapters/test_openai.py tests/services/test_clinical_chat.py`
- 완료: 2026-09-30, 2026-10-29, 2026-11-09, 2026-11-16(SGLang)

#### P-07. 근거 인용과 검색 — 완료
- 연결: R-F07, R-F08, R-F09, R-N09 / D-08, D-15
- 작업 및 변경 파일: `corpus/gate.py`, `corpus/text.py`, `services/clinical_evidence.py`, `corpus_store/retriever.py`, `corpus_store/embedding.py`, `services/term_matcher.py`
- 선행 의존성: P-02, P-12
- 완료 조건: 단일 게이트, 출처 표시 전용 필터, 국내 우선 정렬, 하이브리드 검색 + 하한, 경고 문구 없음
- 검증: `uv run pytest tests/services/test_clinical_evidence.py tests/services/test_term_matcher.py`, DB: `AX_G_TEST_DATABASE_URL=... uv run pytest tests/corpus_store/test_postgres_store.py`
- 완료: 2026-11-10, 2026-11-11, 2026-11-18

#### P-08. 규칙 평가(2단계)와 용량 참고(3단계) — 완료
- 연결: R-F10, R-F11, R-F12, R-F17, R-N06, R-N09 / D-10, D-11
- 작업 및 변경 파일: `services/emr_mapping.py`, `services/clinical_corpus.py`, `services/clinical_recommendation/`, `services/clinical_dosing.py`, `corpus_store/rules.py`, `docs/assessment_schema.md`
- 선행 의존성: P-05, P-07
- 완료 조건: 3값 평가·정렬·`possible` 상한, `eval` 없는 계산식, 입력 없으면 `missing`, 스키마 문서가 코드와 일치
- 검증: `uv run pytest tests/services/test_clinical_recommendation.py tests/services/test_clinical_dosing.py tests/services/test_emr_mapping.py tests/services/test_clinical_corpus.py tests/services/test_assessment_schema.py`, `uv run python -m ax_g_ai.services.clinical_recommendation.schema_doc --check`
- 완료: 2026-11-11

#### P-09. DUR 점검 — 완료
- 연결: R-F13, R-F14, R-N06 / D-12, D-15
- 작업 및 변경 파일: `services/dur_check.py`, `tests/services/test_dur_check.py`
- 선행 의존성: P-10, P-12
- 완료 조건: 처방은 코드 일치만, 질문 약은 단일 성분 코드만, 복합제는 구성 성분 단위로 복용 중 판정, `unmapped` 보고
- 검증: `uv run pytest tests/services/test_dur_check.py`, [dur_name_matching_review.md](dur_name_matching_review.md)
- 완료: 2026-11-11~2026-11-18

#### P-10. 요청별 근거 조립과 질문 사실 — 완료
- 연결: R-F05, R-F10, R-F15, R-N06 / D-07
- 작업 및 변경 파일: `services/clinical_grounding.py`, `services/question_facts.py`, `services/clinical_recommendation/__init__.py`
- 선행 의존성: P-07, P-08
- 완료 조건: 소견 우선순위·충돌 분리, 추천 의도 판단, 소견 추출과 근거 검색 동시 실행, 규칙 근거 번호 유지
- 검증: `uv run pytest tests/services/test_question_facts.py tests/services/test_clinical_recommendation.py`
- 완료: 2026-11-12~2026-11-18

#### P-11. API 통합 — 완료
- 연결: R-F01, R-F05, R-F06, R-F11, R-F22, R-N01, R-N02 / D-01
- 작업 및 변경 파일: `api.py`, `errors.py`
- 선행 의존성: P-04, P-06, P-10
- 완료 조건: SSE 이벤트 순서, 첫 delta 전후 실패 처리, `X-Request-ID`, OpenAPI 요청 스키마
- 검증: `uv run pytest tests/test_api.py tests/test_emr_summary.py tests/test_clinical_recommendation_api.py`
- 완료: 2026-10-30, 2026-11-18

#### P-12. 버전 저장소, 마이그레이션, 적재기 — 완료
- 연결: R-F08, R-F18, R-F19 / D-13, D-14
- 작업 및 변경 파일: `pg_release.py`, `corpus_store/migrations/0001_initial.sql`, `dur_store/migrations/0001_initial.sql`, `corpus_store/loader.py`, `corpus_store/precomputed.py`, `dur_store/snapshot.py`, `dur_store/loader.py`, `dur_store/reader.py`
- 선행 의존성: P-01
- 완료 조건: 비활성 적재 → 검증 → 원자적 활성화, 같은 내용 재사용, 마이그레이션 단일 트랜잭션·advisory lock
- 검증: `uv run pytest tests/test_migrations.py`, DB 테스트
- 위험/승인/가역성: 운영 DB 마이그레이션은 One-way — 적용 전 백업, 새 변경은 `0002_*.sql`로만
- 완료: 2026-11-10, 2026-11-11, 2026-11-18

#### P-13. 라이브 스냅샷 교체 — 완료
- 연결: R-F18 / D-09
- 작업 및 변경 파일: `services/corpus_snapshot.py`, `corpus_store/live.py`
- 선행 의존성: P-07, P-08, P-09, P-12
- 완료 조건: 요청당 스냅샷 하나, 새 활성 ID 감지 시 전체 빌드 후 교체, 실패 시 유지, 준비된 문맥의 사실 재매핑
- 검증: `uv run pytest tests/corpus_store/test_live_corpus.py tests/test_corpus_snapshot.py`
- 위험/승인/가역성: Two-way — 이전 버전을 다시 활성화하면 다음 확인 주기에 반영

#### P-14. 참조 SQLite 변환 — 완료
- 연결: R-F20 / D-14
- 작업 및 변경 파일: `reference_data.py`, `adapters/sqlite_reference_lookup.py`
- 선행 의존성: P-01
- 완료 조건: 허용 opcode 외 Pickle 거부, 질문 약품·상병명 매칭
- 검증: `uv run pytest tests/test_reference_data.py tests/services/test_question_reference_lookup.py`
- 완료: 2026-10-30

#### P-15. 배포 구성 — 완료
- 연결: R-N07, R-N08 / D-18
- 작업 및 변경 파일: `Dockerfile`, `.dockerignore`, `compose*.yaml`, `scripts/build-deployment.sh`, `scripts/start-deployment.sh`, `docs/linux_docker_build.md`
- 선행 의존성: P-11, P-12
- 완료 조건: 내부망·Provider egress 분리, 적재 작업 후 API 기동, Redis·vLLM·SGLang 구성 선택
- 검증: [linux_docker_build.md](linux_docker_build.md) 기동 확인 절차. 자동 테스트 없음
- 위험/승인/가역성: 운영 배포는 승인 대상. 이전 이미지 태그로 되돌림(Two-way)
- 완료: 2026-11-09, 2026-11-12, 2026-11-16

### 2.2 자체 모델 답변 품질 보강 (P-16~P-30)

#### P-16. 프롬프트 데이터 계층 — 완료
- 연결: R-F24 / D-19
- 작업 및 변경 파일: `prompts/data_labels.py`, `prompts/clinical.py`, `config.py`(`AX_G_PROMPT_DATA_LABELS`), `compose.yaml`
- 선행 의존성: P-06
- 완료 조건: 표시자·내부 식별자 없음, 처방일·측정 시점 빈칸 명시, 저장 문맥 불변
- 검증: `uv run pytest tests/test_prompt_data_labels.py tests/services/test_clinical_chat.py`
- 완료: 2026-11-26

#### P-17. DUR 표시 결정화와 의도별 규칙 결과 — 완료
- 연결: R-F25, R-F28 / D-07, D-20
- 작업 및 변경 파일: `services/answer_review.py`(`dur_notice`), `services/question_facts.py`, `services/clinical_grounding.py`(`_medication_view`), `services/clinical_recommendation/__init__.py`(`check_medications`), `prompts/clinical.py`
- 선행 의존성: P-09, P-10
- 완료 조건: 채팅·추천 끝 DUR 블록, DUR만 묻는 질문은 모델 없이 블록, 질문 의도별 규칙 결과
- 검증: `uv run pytest tests/services/test_answer_review.py tests/test_clinical_recommendation_api.py tests/services/test_question_facts.py`
- 완료: 2026-11-26

#### P-18. 답변 앞부분 점검과 고정 안내 — 완료
- 연결: R-F26 / D-06
- 작업 및 변경 파일: `services/answer_review.py`(`check_opening`, `fallback_answer`), `services/clinical_chat.py`
- 선행 의존성: P-06
- 완료 조건: 되풀이 제거, 되풀이뿐·JSON은 1회 재요청, 두 번 실패 시 200 고정 안내, Provider 실패는 502 유지
- 검증: `uv run pytest tests/services/test_answer_review.py`
- 완료: 2026-11-26

#### P-19. 모델 프로필과 모델별 Provider 설정 — 완료
- 연결: R-F23, R-F25 / D-05, D-06, D-18
- 작업 및 변경 파일: `config.py`, `adapters/provider.py`, `adapters/openai.py`, `services/clinical_chat.py`, `prompts/clinical.py`, `compose.yaml`, `compose.sglang.yaml`, `compose.vllm.yaml`, `scripts/start-deployment.sh`, `.env.example`
- 선행 의존성: P-06, P-17
- 완료 조건: OpenAI에 자체 모델 전용 값이면 기동 거부, 지정 작업만 사고 끔, 프로필별 DUR 규칙, 배포 스크립트 적용값 출력
- 검증: `uv run pytest tests/test_config.py tests/adapters/test_openai.py tests/test_prompt_data_labels.py tests/services/test_answer_review.py`, `docker compose … config`
- 위험/승인/가역성: Provider·모델 설정 변경은 배포 승인 대상. Two-way
- 완료: 2026-11-26

#### P-20. JSON 응답 엔드포인트 제거와 스트림 단일 작업 읽기 — 완료
- 연결: R-F01, R-F05, R-F06, R-F10, R-N10 / D-01, D-05, D-06
- 작업 및 변경 파일: `api.py`(`_stream`·`_pump`), `services/clinical_chat.py`, `prompts/clinical.py`, `tests/sse.py`, `benchmarks/runner.py`, `benchmarks/run-benchmark.sh`
- 선행 의존성: P-11
- 완료 조건: JSON 엔드포인트 404, 모든 스트림 `done`, 준비 스트림 뒤 채팅 가능, 벤치마크가 SSE로 동작
- 검증: `uv run pytest tests/test_api.py tests/benchmark`, 서버에서 4개 스트림 `done` 확인
- 위험/승인/가역성: 공개 API 변경 — Bridge가 `/stream` 4개만 쓴다는 확인 후 진행. Two-way
- 완료: 2026-11-26

#### P-21. 문장 단위 검증 — 완료
- 연결: R-F27, R-N11 / D-06, D-21
- 작업 및 변경 파일: `services/answer_verification.py`, `services/clinical_chat.py`, `tests/services/test_answer_verification.py`
- 선행 의존성: P-16, P-18
- 완료 조건: 위반 5종 검출, 알려진 오탐 없음, 재요청·제거·고정 안내, `answer_verified` 로그(본문 없음)
- 검증: `uv run pytest tests/services/test_answer_verification.py`, 179개 답변으로 오탐 보정, 서버 게이트 합격(P-R10)
- 완료: 2026-11-26

#### P-22. 출시 게이트와 품질 모니터링 — 완료
- 연결: R-N11, R-N12 / D-06, D-22
- 작업 및 변경 파일: `benchmarks/gate.py`, `benchmarks/gates.json`, `benchmarks/__main__.py`, `benchmarks/run-benchmark.sh`, `benchmarks/runner.py`, `tests/benchmark/test_gate.py`, `benchmarks/README.md`
- 선행 의존성: P-20, P-21
- 완료 조건: `block` 미달 시 불합격, 측정 안 된 지표 제외
- 검증: `uv run pytest tests/benchmark`
- 위험/승인/가역성: 기준값 변경은 승인 대상. Two-way
- 완료: 2026-11-26

#### P-23. 요약의 기록 블록 — 완료
- 연결: R-F29 / D-06, D-23
- 작업 및 변경 파일: `services/answer_review.py`(`record_notice`), `services/clinical_chat.py`, `prompts/clinical.py`, `tests/services/test_answer_review.py`
- 선행 의존성: P-21
- 완료 조건: 진단·처방이 있으면 요약이 블록으로 끝남, 빈 목록 '기록 없음', 미전달 줄 생략
- 검증: `uv run pytest tests/services/test_answer_review.py tests/services/test_clinical_chat.py`. 서버: 요약 언급률 90.3% → 96.0%(P-R14 1단계)
- 완료: 2026-11-26

#### P-24. 문장 검증의 빈 줄 처리 — 완료
- 연결: R-F27 / D-21
- 작업 및 변경 파일: `services/clinical_chat.py`, `tests/services/test_answer_verification.py`
- 선행 의존성: P-21
- 완료 조건: 빈 줄로 시작하는 답변에서도 첫 문장이 걸리면 재요청
- 검증: `uv run pytest tests/services/test_answer_verification.py`
- 완료: 2026-11-26

#### P-25. Provider 사용량 로그 — 완료
- 연결: R-N13 / D-05
- 작업 및 변경 파일: `adapters/openai.py`, `tests/adapters/test_openai.py`
- 선행 의존성: P-06
- 완료 조건: 작업별 입력·출력·사고 토큰 로그, 본문 없음, 사용량을 못 읽어도 요청 성공
- 검증: `uv run pytest tests/adapters/test_openai.py`
- 완료: 2026-11-26

#### P-26. 추천 입력 상한 설정 — 완료
- 연결: R-F30 / D-02, D-10
- 작업 및 변경 파일: `config.py`, `runtime.py`, `compose.yaml`, `tests/test_config.py`
- 선행 의존성: P-08
- 완료 조건: 설정값이 추천기에 전달됨, 기본값(12·10) 불변
- 검증: `uv run pytest tests/test_config.py tests/test_runtime.py`
- 완료: 2026-11-26

#### P-27. 추적 본문 설정을 셸 값으로 — 완료
- 연결: R-N08 / D-18
- 작업 및 변경 파일: `compose.observability.yaml`, `scripts/start-deployment.sh`, `docs/linux_docker_build.md`
- 완료 조건: 셸 `AI_TRACE_CONTENT=true`가 전달되고 미지정이면 false
- 검증: `docker compose -f compose.yaml -f compose.observability.yaml config`
- 위험/승인/가역성: 본문 기록을 켜면 비식별 EMR·답변이 추적 저장소에 쌓인다 — 운영은 개인정보·보안 승인 후. Two-way
- 완료: 2026-11-26

#### P-28. Provider 스트림 중간 종료 시 멈춤 수정 — 완료
- 연결: R-N10 / D-05
- 작업 및 변경 파일: `adapters/openai.py`(전용 작업 + 큐), `tests/adapters/test_openai.py`
- 선행 의존성: P-24
- 완료 조건: 첫 조각 뒤 `aclose`해도 바로 끝남, 첫 문장 재요청이 완료됨
- 검증: `uv run pytest tests/adapters/test_openai.py tests/services/test_answer_verification.py tests/test_api.py`
- 완료: 2026-11-26(서버 배포 후 P-R14 1단계에서 정상 확인)

#### P-29. 사고 소진 시 사고 없이 재요청 — 완료
- 연결: R-F31 / D-05
- 작업 및 변경 파일: `services/ports.py`, `adapters/openai.py`, `adapters/provider.py`, `tests/adapters/test_openai.py`
- 선행 의존성: P-28
- 완료 조건: 답 없이 길이 한도로 끝난 요청이 사고 끔 설정으로 다시 가서 답을 냄, 사고가 꺼진 요청·OpenAI는 재요청 없음
- 검증: `uv run pytest tests/adapters/test_openai.py`. 서버: 추천 30건 모두 성공(502 없음, 2026-11-27)
- 완료: 2026-11-27

#### P-30. 사고 길이 상한(선택) — 완료 · 운영 확인 남음
- 연결: R-F32 / D-05, D-18
- 작업 및 변경 파일: `config.py`(`AI_THINKING_BUDGET`), `adapters/provider.py`, `compose.sglang.yaml`, `scripts/start-deployment.sh`, `tests/adapters/test_openai.py`, `tests/test_config.py`, `docs/linux_docker_build.md`
- 선행 의존성: P-19
- 완료 조건: 미설정 시 변화 없음, 설정 시 처리기 이름 참조와 상한이 요청에 실림, OpenAI면 기동 거부
- 검증: `uv run pytest tests/adapters/test_openai.py tests/test_config.py`, `docker compose … config`
- 위험/승인/가역성: SGLang 옵션은 보안 검토 후. Two-way
- 완료: 2026-11-27(로컬). 서버 효과는 P-R14 3단계

### 2.3 출력·배포 편의 (P-31~P-32)

#### P-31. 스트림 출력 속도 조절 — 완료
- 연결: R-N14 / D-24, D-01, D-02
- 작업 및 변경 파일: `api.py`(→ 이후 `edge.py`로 이동), `config.py`, `runtime.py`, `tests/test_api.py`, `tests/test_config.py`, `docs/contracts/bridge-ai-api-spec.md`
- 선행 의존성: P-20, P-21
- 완료 조건: 이어 붙인 답변·`done`·`error`가 끔과 같음, 첫 조각 즉시, 간격 중 생성 계속, 분할 1초 이하, `0`이면 문장 단위
- 검증: `uv run pytest tests/test_api.py tests/test_config.py`
- 위험/승인/가역성: Two-way(`AX_G_STREAM_CHUNK_CHARS=0`)
- 완료: 2026-11-30. Bridge 화면 확인은 P-R11

#### P-32. 커밋별 배포 압축 파일(로컬) — 완료
- 연결: R-N15 / D-25, D-18
- 작업 및 변경 파일: `scripts/git-hooks/post-commit`, `scripts/build-commit-bundle.sh`, `scripts/install-git-hooks.sh`, `.dockerignore`, `docs/linux_docker_build.md`
- 선행 의존성: P-15
- 완료 조건: 대상 경로 커밋 → 백그라운드로 SHA 이름 압축 파일·`.sha256`, 대상 밖·`AX_G_SKIP_BUNDLE=1`은 빌드 없음, 미커밋 변경 미포함, 대기열은 최신만, 실패 시 파일 없음, 최근 3개 보관
- 검증: 임시 저장소에서 훅 판정·잠금·대기열 확인, 작은 구성 실제 빌드 1회(`verify-deployment.sh` 통과)
- 위험/승인/가역성: 개발 PC 디스크(파일당 약 2.8GB × 보관 개수). Two-way(`git config --unset core.hooksPath`)
- 완료: 2026-11-30

### 2.4 일반 사용자 프로필 (P-33~P-40)

#### P-33. 공용 검증 답변 스트림과 근거 검색 함수 분리 — 완료
- 연결: R-N18, R-F34 / D-32
- 작업 및 변경 파일: `services/answer_stream.py`, `services/clinical_chat.py`, `services/clinical_evidence.py`(`search_evidence`)
- 완료 조건: 임상 채팅의 재요청·제거·고정 안내·로그 문구가 그대로, 기존 테스트 무변경 통과
- 검증: `uv run pytest tests/services tests/test_api.py`
- 완료: 2026-11-30

#### P-34. OCR 포트·NCP 어댑터·설정 — 완료
- 연결: R-F37, R-F33 / D-30, D-02, D-26
- 작업 및 변경 파일: `services/ports.py`(`OcrClient`), `errors.py`, `adapters/ncp_ocr.py`, `config.py`, `tests/adapters/test_ncp_ocr.py`, `tests/test_config.py`
- 완료 조건: 요청 형식·헤더, 성공 텍스트 조립, 실패 → `OcrFailedError`(비밀값·본문 없음), 필수값 누락과 consumer + Redis URL → `ConfigurationError`
- 검증: `uv run pytest tests/adapters/test_ncp_ocr.py tests/test_config.py`
- 위험/승인/가역성: 실제 NCP 호출은 하지 않았다(실호출 미검증). Two-way
- 완료: 2026-11-30

#### P-35. 공용 HTTP 경계와 프로필별 앱 — 완료
- 연결: R-F33, R-N18 / D-26, D-27
- 작업 및 변경 파일: `edge.py`, `api.py`, `consumer_api.py`, `adapters/__init__.py`(지연 import), `tests/test_architecture.py`
- 선행 의존성: P-33, P-34
- 완료 조건: 임상 API 테스트 그대로 통과, consumer 앱의 `/internal/v1/...` 404, 금지 import 시 구조 테스트 실패
- 검증: `uv run pytest tests/test_api.py tests/test_readiness.py tests/test_architecture.py tests/test_consumer_api.py`
- 완료: 2026-11-30

#### P-36. 건강 질의응답 — 완료
- 연결: R-F34, R-N17 / D-27, D-28, D-32
- 작업 및 변경 파일: `prompts/consumer.py`, `services/consumer_health.py`, `consumer_api.py`, `tests/services/test_consumer_health.py`, `tests/test_consumer_api.py`
- 선행 의존성: P-35
- 완료 조건: 이력·근거가 프롬프트에 실림, 처방 명령형 문장 제거, `meta.evidence`, 잘못된 필드·긴 이력 400
- 검증: `uv run pytest tests/services/test_consumer_health.py tests/test_consumer_api.py`
- 완료: 2026-11-30(가짜 Provider). 실제 모델 품질은 P-R15

#### P-37. 처방전 분석(결정적 부분) — 완료
- 연결: R-F35, R-F36, R-N17 / D-29
- 작업 및 변경 파일: `services/prescription.py`, `services/dur_check.py`(`DurChecker.product`), `services/clinical_recommendation/__init__.py`(`ClinicalRecommender.dur`), `tests/services/test_prescription.py`
- 선행 의존성: P-34
- 완료 조건: 9자리 약·KCD 코드 추출(3자리 포함, 주민번호·전화번호 제외), DUR 대조·`unmapped_codes`, 출처 표시 전용이면 참조 DB 미사용, 코드 없음 → 422, 실제 `data/dur` 사례
- 검증: `uv run pytest tests/services/test_prescription.py tests/services/test_dur_check.py`
- 완료: 2026-11-30

#### P-38. 처방전 분석 API·설명 스트림·런타임 조립 — 완료
- 연결: R-F33, R-F34, R-F35, R-F37, R-N17 / D-26, D-27, D-28, D-30
- 작업 및 변경 파일: `consumer_api.py`, `services/consumer_health.py`, `runtime.py`, `tests/test_consumer_api.py`, `tests/test_runtime.py`
- 선행 의존성: P-36, P-37
- 완료 조건: 이미지 검사 400, OCR 없음 503·실패 502·코드 없음 422, Provider 입력에 OCR 원문 없음, 인식 결과·DUR 블록, 로그에 코드·원문 없음, 프로필별 조립
- 검증: `uv run pytest tests/test_consumer_api.py tests/test_runtime.py`
- 완료: 2026-11-30

#### P-39. 일반 사용자 compose 구성 — 완료
- 연결: R-N16 / D-31
- 작업 및 변경 파일: `compose.consumer.yaml`, `compose.consumer.sglang.yaml`, `compose.consumer.vllm.yaml`, `scripts/start-deployment.sh`(`--consumer`), `scripts/build-deployment.sh`, `scripts/verify-deployment.sh`, `tests/test_compose_consumer.py`, `docs/linux_docker_build.md`
- 선행 의존성: P-38
- 완료 조건: consumer 서비스에 `bridge-ai`·`ai-*`·`api-ingress`·`env_file`·Redis 비밀값 없음, 기본 바인딩 127.0.0.1, `docker compose … config` 통과
- 검증: `uv run pytest tests/test_compose_consumer.py`, `docker compose -f compose.yaml -f compose.consumer.yaml config --quiet`, `bash -n scripts/start-deployment.sh`
- 위험/승인/가역성: 호스트 포트 공개 범위는 승인 대상. Two-way(overlay 제외)
- 완료: 2026-11-30(OpenAI·SGLang·vLLM·Redis 조합 config 확인). 실제 서버 기동은 배포 승인 대상

#### P-40. 문서·명세 갱신과 전체 검증 — 완료
- 연결: R-F33~R-F37, R-N16~R-N18 / D-26~D-32
- 작업 및 변경 파일: `docs/contracts/consumer-api-spec.md`, `docs/linux_docker_build.md` 7절
- 선행 의존성: P-33~P-39
- 완료 조건: `ruff`·`pytest`·`mypy` 통과, 명세가 코드의 요청·응답·오류 코드와 일치
- 검증: 5절 명령
- 완료: 2026-11-30

### 2.5 처방전 OCR·공개 약 정보 (P-41~P-46)

#### P-41. OpenAI OCR 어댑터와 배포 기본값 — 완료 · 운영 확인 남음
- 연결: R-F37, R-F35, R-N16, R-N17 / D-30, D-31, D-02
- 작업 및 변경 파일: `adapters/openai_ocr.py`, `config.py`(`openai`, `ocr_model`), `runtime.py`(키 없음 경고), `compose.consumer.yaml`(기본 `openai`), `.env.example`, `tests/adapters/test_openai_ocr.py`, `tests/test_config.py`, `tests/test_consumer_api.py`, `tests/test_compose_consumer.py`, `docs/contracts/consumer-api-spec.md`, `docs/linux_docker_build.md`
- 선행 의존성: P-34, P-38, P-39
- 완료 조건: Chat Completions 형식(`store=false`)·재시도 없음, 실패 분류(잘림·거부·HTTP·시간 초과·형식), 키 없음 → 503과 경고, 키 있음 → `/ready`의 `ocr: configured`, compose 기본 `openai`
- 검증: `uv run pytest tests/adapters/test_openai_ocr.py tests/test_config.py tests/test_consumer_api.py tests/test_compose_consumer.py`
- 위험/승인/가역성: 처방전 이미지가 OpenAI로 나간다(사용자 승인 간주 2026-12-01, One-way). 되돌리기는 `AX_G_OCR_PROVIDER=none` 또는 `ncp_clova`(Two-way)
- 완료: 2026-12-01(로컬, 커밋 `25af6cf`). 실제 OpenAI 호출·인식률은 P-R15

#### P-42. 공개 약·상병 스냅샷 빌드와 e약은요 받기 도구 — 완료 · 운영 확인 남음
- 연결: R-F38 / D-33
- 작업 및 변경 파일: `drug_info_store/__init__.py`, `drug_info_store/snapshot.py`(`ax-g-ai-build-drug-info`), `drug_info_store/fetch.py`(`ax-g-ai-fetch-easy-drug`), `pyproject.toml`, `.gitignore`, `tests/drug_info_store/test_snapshot.py`, `tests/drug_info_store/test_fetch.py`
- 완료 조건: 헤더로 원본 판별(UTF-8·cp949), 제외 건수, HTML 태그 제거, 원천 일부만 있어도 빌드, manifest 해시 검증, 받기 도구의 페이지 순회·키 비노출
- 검증: `uv run pytest tests/drug_info_store`
- 위험/승인/가역성: 실제 공공데이터포털 호출은 운영자가 인증키로 한다. Two-way
- 완료: 2026-12-01(로컬). 실제 원본 3종은 받지 않았다(`data/drug_info`는 `.gitkeep`뿐) — P-R15

#### P-43. `drug_info` 스키마·적재기·읽기 — 완료 · 운영 확인 남음
- 연결: R-F38 / D-33
- 작업 및 변경 파일: `drug_info_store/migrations/0001_initial.sql`, `drug_info_store/loader.py`(`ax-g-ai-load-drug-info`), `drug_info_store/reader.py`, `config.py`(`drug_info_snapshot_dir`, `drug_info_enabled`), `Dockerfile`(`COPY data/drug_info`), `.dockerignore`, `compose.consumer.yaml`(`drug-info-loader`), `tests/drug_info_store/test_loader.py`
- 선행 의존성: P-42
- 완료 조건: 같은 내용 재사용, 행 수 검증, 활성 전환, 스냅샷 없음 → 건너뜀(0), 활성 데이터셋 읽기
- 검증: `uv run pytest tests/drug_info_store`, `AX_G_TEST_DATABASE_URL=… uv run pytest tests/drug_info_store/test_loader.py`(일회용 pgvector 0.8.7-pg16로 35개 통과), `docker compose … config`
- 위험/승인/가역성: 새 스키마 추가(기존 스키마 불변). 롤백 `--activate <id>` 또는 `AX_G_DRUG_INFO_ENABLED=false`. Two-way
- 완료: 2026-12-01. 실데이터 적재는 P-R15

#### P-44. 처방전 분석에 공개 약 정보 반영 — 완료 · 운영 확인 남음
- 연결: R-F39, R-N17 / D-34, D-29
- 작업 및 변경 파일: `services/drug_info.py`, `services/prescription.py`, `prompts/consumer.py`, `consumer_api.py`(`/ready`의 `drug_info`), `runtime.py`, `tests/services/test_drug_info.py`, `tests/services/test_prescription.py`, `tests/test_consumer_api.py`
- 선행 의존성: P-43
- 완료 조건: 코드 → e약은요 정보·상병명, `info_source`·`sources`, 출처 표시 전용에서도 사용, 데이터 없으면 기존 결과와 같음, Provider 입력·검증 사실에 포함
- 검증: `uv run pytest tests/services/test_drug_info.py tests/services/test_prescription.py tests/test_consumer_api.py`
- 완료: 2026-12-01(픽스처 데이터). 실데이터 제품코드 일치율은 P-R15

#### P-45. 처방전 요약 — 완료
- 연결: R-F40 / D-35
- 작업 및 변경 파일: `services/prescription.py`(`PrescriptionSummary`, `prescription_notice`), `tests/services/test_prescription.py`, `tests/test_consumer_api.py`
- 선행 의존성: P-44
- 완료 조건: `meta.prescription.summary` 항목·건수, 인식 결과 블록의 용도·출처 줄, Provider 호출 1회
- 검증: 같은 테스트
- 완료: 2026-12-01

#### P-46. 문서·명세·배포 안내 — 완료
- 연결: R-F38~R-F40 / D-33~D-35
- 작업 및 변경 파일: `docs/contracts/consumer-api-spec.md`, `docs/linux_docker_build.md`(공개 약·상병 데이터 절), `.env.example`
- 선행 의존성: P-42~P-45
- 완료 조건: 명세가 응답 필드와 일치, 원본 3종을 받아 적재하는 절차가 문서에 있음
- 검증: 5절 명령
- 완료: 2026-12-01. `docs/linux_docker_build.md`의 공개 약 데이터 절과 OCR 설명 갱신은 아직 커밋하지 않았다(작업 트리 변경)

## 3. 남은 작업

### 3.1 닫은 항목

| Step | 결과 |
|---|---|
| P-R01. mypy 기존 오류 정리 | 완료 — 2026-11-26 오류 0, 2026-12-02 재확인(75개 파일) |
| P-R07. 검사값 추이 변수 계산 | 완료 — 2026-12-02. 연결 R-F17 / D-10. `services/emr_mapping.py`(`_trends`, 시계열 수집), `tests/services/test_emr_mapping.py`(추이 8개·기간 경계·날짜 없음·시간대·eGFR 대체·실제 말뭉치 AKI 규칙 334-C01-K1). 변수 8개를 계산하고, 기준 정의가 원문에 없는 `SCr_rise_pct`·`weight_loss_pct`·`HBsAg_positive_months`는 계산하지 않는다(요구사항 6절 확인 필요). 검증: `uv run pytest tests/services/test_emr_mapping.py`(28개 통과), 5절 전체 |
| P-R09. 기존 문서 불일치 정리 | 완료 — 2026-12-02. 연결 R-N09, R-F18 / D-08, D-09. `docs/clinical_corpus_postgres.md`: 미검수 경고 문장, `clinical_recommendation/` 패키지 링크, 규칙 재적재(라이브 교체), 추이 변수 설명을 고쳤고, 같은 원인으로 틀린 DUR 롤백 "재시작"·"API 시작 시" 문장도 함께 고쳤다 |
| P-R10. 배포 후 검증(P-19~P-22) | 완료 — 2026-11-26 L1-30B 게이트 합격(`benchmarks/output/session-20261126-141153-l30b-verified`). 성공률 100%, 잔여 위반 0, 준비 요약 첫 글자 8.0초 → 0.17초. 발견한 빈 줄 결함은 P-24, 요약 언급률 하락은 P-23으로 해결 |

### 3.2 진행 중

#### P-R14. 추천 지연 실험과 배포 후 재검증 — 진행 중
- 연결: R-F29, R-F30, R-F32, R-N12, R-N13 / D-10, D-22, D-23, D-05
- 작업: (1단계) P-23~P-28 배포 후 기준 측정, (2단계) 추천 입력 상한 축소, (3단계) `AI_THINKING_BUDGET` 적용 후 추천 묶음·반복 실험 재실행, `provider_usage`·`provider_thinking_exhausted`로 비교
- 선행 의존성: 서버 배포(승인 대상), GPU 사용 가능 시간
- 완료 조건: 게이트 합격을 유지하는 값이 있으면 배포 기본값으로 제안(설계 문서부터), 없으면 기본값 유지
- 검증: `gate.json`, `provider_usage` 로그
- 진행 기록:
  - 1단계(2026-11-26, `session-20261126-162920-l30b-p28`) **완료 — 게이트 합격**. 요약 언급 96.0%, 채팅 96.0%, 잔여 위반 0, 성공률 100%(추천 9/10). 추천 첫 글자 p50 24.4초. 추천 1건 502(사고가 출력 한도 소진으로 추정 → P-29로 해결).
  - 2단계(2026-11-27, 상한 6·6) **완료 — 채택하지 않음**. 첫 글자 p50 24.4 → 25.3초로 변화 없고 30건 중 2건이 출력 한도에서 잘렸다. 상한은 기본값(12·10) 유지.
  - 3단계(2026-11-27, `AI_THINKING_BUDGET=3000`) **부분 — GPU 사용 요청으로 중단**. 게이트 합격, 추천 10/10, rec-013 성공. 첫 글자 p50 26.4초로 개선 없음, rec-025 61.4초. 상한 미적용인지 첫 문장 재요청인지 서버 로그(`provider_usage`의 `output_tokens`, `answer_verified`의 `regenerated`)로 확인한 뒤 남은 반복 측정을 진행한다.

#### P-R13. 남은 속도 개선 후보 — 진행 중
- 연결: R-F23, R-F32 / D-05, D-18
- 작업 후보(측정 후 선택): ~~SGLang 사고 길이 상한~~(P-30으로 구현, 효과는 P-R14), NGRAM 추측 디코딩, 사고 중 진행 상태 이벤트(Bridge 협의), 기록 조회 질문의 코드 표 답변
- 선행 의존성: P-R14 3단계 결과
- 완료 조건: 채택한 항목은 요구사항부터 추가

### 3.3 미착수 — 외부 입력 대기

#### P-R02. DUR 이름 매칭 약사 검토 반영
- 연결: R-F14 / D-12
- 작업 및 변경 파일: `services/dur_check.py`(`_SAME_INGREDIENT`, `_SALT_WORDS`, `_KO_NOT_INGREDIENT`), `tests/services/test_dur_check.py`
- 선행 의존성: 약사 검토 결과([dur_name_matching_review.md](dur_name_matching_review.md) 7절)
- 완료 조건: 다른 성분으로 판정된 별칭 제거, 추가 요청 표기 반영, 수정 전후 비교 갱신
- 검증: `uv run pytest tests/services/test_dur_check.py`, 비교 스크립트 재실행
- 위험/승인/가역성: 점검 대상 코드가 바뀌므로 약사 승인 후 반영. Two-way

#### P-R03. 노인주의 기준 나이 확인
- 연결: R-F13 / D-12
- 작업 및 변경 파일: `services/dur_check.py`(`ELDERLY_AGE = 65`)
- 선행 의존성: 공고 원문 대조
- 완료 조건: 원문과 기준 일치 확인 또는 수정
- 검증: `uv run pytest tests/services/test_dur_check.py`

#### P-R04. DUR 용량주의·투여기간주의 목록 추가
- 연결: R-F13 / D-12, D-13, D-14
- 작업 및 변경 파일: `dur_store/migrations/0002_*.sql`(예상 경로 — 현재 `0001_initial.sql`만 있고 98행에 추가 예정 주석), `dur_store/snapshot.py`, `dur_store/loader.py`, `dur_store/reader.py`, `services/dur_check.py`
- 선행 의존성: 원본 파일 확보(확인 필요)
- 완료 조건: 같은 형태(`dataset_id` + 성분코드) 표 추가, 적재·점검·응답 필드
- 검증: DB 테스트, `tests/services/test_dur_check.py` 사례 추가
- 위험/승인/가역성: 스키마 마이그레이션 One-way — 백업 후 적용

#### P-R05. 말뭉치 의료진 검수
- 연결: R-F07, R-F10, R-N09 / D-08, D-10
- 작업 및 변경 파일: 말뭉치 원천(`text_data/claims`), 빌드·적재
- 선행 의존성: 의료진 검수
- 완료 조건: 검수 완료 항목 `review_status: approved`, 운영 설정의 미검수 포함 여부 결정
- 검증: 적재 후 `/internal/v1/clinical-recommendations/findings`의 `unreviewed_rules` 감소

#### P-R06. 병원 코드 매핑
- 연결: R-F17 / D-10
- 작업 및 변경 파일: `text_data/mappings/sites/<병원>.json`(예상 경로), `AX_G_SITE_CODE_MAP_PATH`
- 선행 의존성: 병원 검사 코드 목록
- 완료 조건: 실 EMR 검사 코드가 `mapping_issues` 없이 규칙 값으로 쓰임
- 검증: `uv run pytest tests/services/test_emr_mapping.py`, `tests/manual/test_live_emr_chat.py`

#### P-R08. 생성 결과 평가셋
- 연결: R-F01, R-F05, R-F08, R-F10 / D-06, D-08
- 작업 및 변경 파일: 평가 질문·기대 근거 세트(예상 경로 `tests/manual/` 또는 별도 평가 폴더)
- 선행 의존성: 평가 지표·합격 기준 결정(확인 필요)
- 완료 조건: 요약·채팅·추천 문장과 근거 검색의 지표·합격 기준 확정, 하한·가중치 재보정
- 검증: 평가 실행 결과 기록

#### P-R11. Bridge 공유
- 연결: R-F25, R-F26, R-F27, R-N14 / D-01, D-06, D-20, D-24
- 작업: 고정 안내 문장이 200으로 오는 점, `delta`가 몇 글자 조각으로 오는 점(이어 붙이기만 하면 됨), DUR만 묻는 질문은 블록 뒤 해설로 끝나는 점을 Bridge에 공유([contracts/bridge-ai-api-spec.md](contracts/bridge-ai-api-spec.md))
- 완료 조건: Bridge 화면 처리(재시도 버튼·부분 표시) 확인

#### P-R12. `capable` 프로필의 OpenAI 경로 평가
- 연결: R-F23, R-F25 / D-06
- 작업: 같은 반복 실험·벤치마크·게이트를 OpenAI로 실행
- 선행 의존성: OpenAI 키(확인 필요), 비용 승인
- 완료 조건: `capable`이 OpenAI 답변을 나쁘게 만들지 않음을 기록

#### P-R15. `consumer` 남은 결정과 측정
- 연결: R-F34, R-F35, R-F37, R-F38, R-F39, R-N16 / D-28, D-29, D-30, D-31, D-33, D-34
- 작업:
  1. 운영자가 원본 3종(약가마스터·상병마스터·e약은요)을 받아 빌드·적재하고, 약가마스터 제품코드 ↔ DUR 제품코드 일치율 확인
  2. 처방전 표본으로 엔진별 코드 인식률 측정(OpenAI·NCP), 실제 OpenAI·NCP 호출 확인
  3. OpenAI 데이터 보관 조건(ZDR) 확인, 일반 지식 허용 정책 결정
  4. 답변·OCR 평가셋과 합격 기준, 전문의약품 정보(식약처 의약품 제품 허가정보) 추가 검토
  5. DB 읽기 전용 계정, 앱 백엔드 공개 방식(인증·TLS)
- 선행 의존성: 각 승인, 공공데이터포털 인증키
- 완료 조건: 측정 결과 기록, 채택한 항목은 요구사항부터 갱신
- 위험/승인/가역성: 외부 OCR 실호출은 실명·주민번호가 든 이미지 전송(One-way) — 표본은 합성·동의 이미지로. 포트 공개·계정 분리는 Two-way

#### P-R16. STT 평가셋과 엔진·힌트 비교
- 연결: R-F41, R-F44 / D-36, D-39
- 작업: 합성 또는 동의받은 의사 질의 음성 + 참조 전사문 평가셋 구성(무음·잡음 클립 포함). OpenAI와 로컬 Whisper, 문맥 힌트 유무를 같은 평가셋으로 비교(문자 오류율, 약품명·검사 약어 재현율, 숫자·단위 일치율, 무음 클립 환각 수, 지연 시간). 평가 실행기 방식은 n-note `run_model_eval.py`를 참고한다
- 선행 의존성: P-48, P-49, 평가셋 음성 확보, 합격 기준 결정(확인 필요), OpenAI 전송 승인(실제 음성이면)
- 완료 조건: 결과 기록, 기본 엔진·힌트 결정. 합격 기준 미달이면 해당 엔진·힌트를 기본값으로 채택하지 않는다
- 위험/승인/가역성: 평가셋에 실제 환자 음성을 쓰지 않는다

### 3.4 의료진 음성 입력 — 완료 (P-47~P-51, P-53) · P-52 보류

순서: 계약(P-47) → 엔진 경계(P-48) → 결정적 정리·비식별화·힌트(P-49) → API(P-50) → 배포 설정(P-51) → 구조·문서(P-53). P-52(전처리)는 보류.
새 패키지 없이 진행한다(`openai` SDK는 이미 의존성). 테스트는 가짜 STT 서버(`httpx.MockTransport`)로 하고 실제 엔진을 부르지 않는다. 개발 PC에는 GPU가 없으므로 로컬 Whisper는 같은 가짜 서버로 `openai_compatible` 경로만 검증한다.

#### P-47. 설정·포트·오류 계약 — 완료
- 연결: R-F41, R-F42, R-N19 / D-36, D-37, D-02
- 작업 및 변경 파일: `config.py`(`stt_*` 필드와 검사 — `openai_compatible` 필수값, `stt_require_local`, 크기 범위, 힌트 길이), `services/ports.py`(`SpeechToTextClient`, `AudioFormat`, `SpeechText`), `errors.py`(`SttUnavailableError`, `SttFailedError`, `InvalidAudioError`, `SpeechNotRecognizedError`), `edge.py` 오류 대응(503·502·400·422 코드), `tests/test_config.py`
- 선행 의존성: 없음
- 완료 조건: 코드 기본 `none`, 잘못된 조합은 `ConfigurationError`(fail-closed 앱), 오류 코드 4종이 R-F42와 같음
- 검증: `uv run pytest tests/test_config.py tests/test_api.py`
- 위험/승인/가역성: 기본 꺼짐이라 기존 동작 불변. Two-way
- 완료: 2026-12-03. `edge.py`는 바꿀 필요가 없었다(오류 대응은 `api.py`의 `_ERROR_RESPONSES`)

#### P-48. OpenAI·로컬 Whisper 어댑터와 조립 — 완료
- 연결: R-F41, R-F44, R-N19 / D-36
- 작업 및 변경 파일: `adapters/openai_stt.py`(`OpenAISpeechToTextClient`), `runtime.py`(`_stt_client`, 키 없음 경고, 종료 시 닫기), `api.py`(`ReadinessBody.stt`), `tests/adapters/test_openai_stt.py`, `tests/test_transcription_api.py`(runtime 조립)
- 선행 의존성: P-47
- 완료 조건: `base_url` 유무로 두 엔진 처리, 요청에 `model`·`language`·`prompt`·파일 이름 확장자 포함, `max_retries=0`·제한 시간, 실패 분류 4종, 로그 `stt_usage`에 본문 없음, `/ready`의 `stt` 값
- 검증: `uv run pytest tests/adapters/test_openai_stt.py tests/test_transcription_api.py tests/test_readiness.py` — `httpx.MockTransport` 가짜 응답으로 `openai`·`openai_compatible` 두 경우가 같은 `SpeechText`를 내는지, runtime 조립(꺼짐·키 없음·OpenAI·로컬)을 확인. 실제 uvicorn + 로컬 가짜 Whisper HTTP 서버로 끝까지 한 번 확인
- 완료: 2026-12-03. 로컬 Whisper에는 OpenAI 키를 보내지 않는다(`EMPTY`). 실제 OpenAI·GPU 서버 호출은 미실행(P-R16)

#### P-49. 전사문 정리·비식별화와 문맥 힌트 — 완료
- 연결: R-F43, R-F44, R-F46 / D-38, D-39, D-42
- 작업 및 변경 파일: `services/speech.py`(`clean_transcript`, `redact_transcript`), `prompts/speech.py`(`DEFAULT_STT_PROMPT`, `STT_PROMPT_VERSION`), `tests/services/test_speech.py`
- 선행 의존성: P-47
- 완료 조건: R-F43 수용 기준의 두 임상 문장 보존, 환각 문구만 있는 전사문 → 빈 결과, 문장·단어 루프 축약, 약품명·숫자 불변. R-F46 종류별 치환과 오탐 사례(약품명·직함·수치) 보존. 힌트에 환자 정보 없음·길이 200자 이하
- 검증: `uv run pytest tests/services/test_speech.py`
- 완료: 2026-12-03. 힌트 143자

#### P-50. 전사 API — 완료
- 연결: R-F42, R-F43, R-F46, R-N19, R-N20 / D-37, D-42
- 작업 및 변경 파일: `api.py`(`POST /internal/v1/transcriptions`, `TranscriptionRequestBody`, `TranscriptionBody`, base64·크기·형식 서명 검사), `tests/test_transcription_api.py`
- 선행 의존성: P-48, P-49
- 완료 조건: 정상 200 응답 필드(비식별화한 `text`, `redaction_count`), 400(추가 필드·base64·서명·크기 — 상한 초과는 복호화 전에 거부)·422·502·503, 응답·로그에 엔진 원문 오류·키·전사문 없음, 환자 문맥 저장소 호출 없음, consumer 프로필에서는 404
- 검증: `uv run pytest tests/test_transcription_api.py tests/test_api.py tests/test_consumer_api.py`
- 완료: 2026-12-03. 기존 `tests/test_api.py`의 공개 경로 목록과 `tests/test_readiness.py`의 `/ready` 전체 비교에 새 경로·`stt` 필드를 더했다(R-F42·R-N20 계약 추가)

#### P-51. 배포 설정 — 완료
- 연결: R-F41, R-N19 / D-41
- 작업 및 변경 파일: `compose.yaml`(`AX_G_STT_PROVIDER` 기본 `none`, `AX_G_STT_URL`·`AX_G_STT_MODEL`·`AX_G_STT_REQUIRE_LOCAL` 셸 값 전달), `.env.example`(`AX_G_STT_SECRET`와 켜는 방법 설명), `tests/test_compose_stt.py`
- 선행 의존성: P-48
- 완료 조건: 기본 구성에서 STT 꺼짐, 셸 값으로 `openai`·`openai_compatible`(GPU 서버 URL)을 켤 수 있음, 비밀값은 `.env`에만
- 검증: `uv run pytest tests/test_compose_stt.py`, `docker compose -f compose.yaml config --quiet`(Docker 있을 때)
- 위험/승인/가역성: `openai`로 켜면 의사 음성이 외부로 나간다(One-way, 사용자 결정 2026-12-03 — 선택 기능으로 구현 우선). 끄기는 `AX_G_STT_PROVIDER=none`(Two-way). GPU 서버의 Whisper 서버 구성은 이 저장소 밖(운영자)
- 완료: 2026-12-03. `docker compose -f compose.yaml config` 통과

#### P-52. 음성 전처리 — 보류
- 연결: R-F45 / D-40
- 상태: 보류(사용자 결정 2026-12-03). 이 API에 전처리를 넣지 않는다. 재개 조건과 설계는 D-40
- 재개 조건: GPU 서버에서 브라우저 녹음 형식이 전사되지 않음, 또는 STT 평가(P-R16)에서 무음 환각이 문제로 확인됨. 재개 시 새 패키지(`av`·`numpy`) 승인이 필요하다

#### P-53. 구조 테스트·명세·배포 문서 — 완료
- 연결: R-N20, R-F42 / D-17, D-37
- 작업 및 변경 파일: `tests/test_architecture.py`(`services/speech`가 `main_bridge`·문맥 저장소·답변 생성 모듈을 import하지 않음), `docs/contracts/bridge-ai-api-spec.md`(전사 API — 요청·응답·오류, 전사문은 확인 후 `question`으로 보낸다는 흐름), `docs/linux_docker_build.md`(STT 켜기 — OpenAI·GPU 서버 Whisper, 끄기), `docs/current_architecture.md`(STT 경계 행)
- 선행 의존성: P-50, P-51
- 완료 조건: 명세가 응답 필드와 일치, 5절 전체 검증 통과, 이 문서·요구사항 상태 갱신
- 검증: 5절 명령
- 완료: 2026-12-03

## 4. 후속 제안 (요구사항 미정)

요구사항에 없으므로 Step으로 두지 않는다. 채택하면 요구사항부터 추가한다.

- 운영 전환 보안: API 인증·인가, 영속 감사 저장소, Redis TLS·계정 분리([current_architecture.md](current_architecture.md) 마지막 절). 승인 필요.
- 근거 노출 기록(`evidence_exposure`)·검수 피드백(`review_feedback`) 기록 경로와 보관 기간. 테이블만 있다.
- 운영 서버(x86_64)에서 TEI 임베딩 성능 재측정.
- 예전 ai_health의 다국어 응답·SOAP·PDF 챗봇(요구사항 Out of scope).
- 음성 입력 확장(요구사항 Out of scope): 준비된 환자의 처방 약 이름을 STT 문맥 힌트에 더하기(약품명 인식 개선, 약 이름이 외부 엔진으로 감), 전사문 약품명 후보 표시(약가마스터·용어 매처로 후보만 제시, 자동 교정 없음), `consumer` 음성 입력, 실시간 청크 전사, 질문 비식별화(요구사항 6절 결정에 따라).

## 5. 전체 검증

```bash
uv run ruff check src tests benchmarks          # 오류 0 — 2026-12-02 (저장소 전체로 돌리면 text_data/tools의 기존 오류 5개, 이번 범위 밖)
uv run pytest                                   # 434 통과, 23 건너뜀(Redis·DB 없음) — 2026-12-03(음성 입력 후)
uv run mypy                                     # 오류 0(78개 파일) — 2026-12-03
AX_G_TEST_DATABASE_URL=postgresql://... uv run pytest tests/corpus_store tests/test_migrations.py tests/drug_info_store
uv run python -m ax_g_ai.services.clinical_recommendation.schema_doc --check
uv run python -m benchmarks gate <core 실행> --recommendation-run <recommendation 실행>   # 출시 게이트(서버)
docker compose -f compose.yaml -f compose.consumer.yaml config --quiet                     # 배포 구성(Docker 있을 때)
```

## 6. 문서 검증 결과

- 모든 `R-*`는 `D-*`·`P-*`·검증으로 연결된다([requirements.md](requirements.md) 7절, [software_design.md](software_design.md) 7절).
- 모든 `P-*`·`P-R*`는 하나 이상의 `R-*`와 `D-*`에 연결된다.
- 차단 요소: 없음. 음성 입력(P-47~P-51, P-53)은 구현·로컬 검증을 마쳤다. 실제 OpenAI·GPU 서버 호출과 인식 품질은 P-R16(평가셋·합격 기준 필요), 전처리 P-52는 보류다.
- 음성 입력 전 기존 구현은 모두 끝났고, 남은 것은 외부 입력(약사·의료진 검토, 원본 파일, 키·승인)과 서버 측정이다.
- 작업 트리에 커밋하지 않은 변경이 있다: `docs/linux_docker_build.md`(P-46 배포 안내), 이 문서 3종, P-R07(`services/emr_mapping.py`, `tests/services/test_emr_mapping.py`), P-R09(`docs/clinical_corpus_postgres.md`).
