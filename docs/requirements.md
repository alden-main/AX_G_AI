# AX-G AI 요구사항 정의서

> 기준: 2026-12-02, 커밋 `25af6cf`. 요구사항은 코드·테스트·계약 문서에서 확인한 동작이며 근거를 검증 열에 적었다.
> 설계는 [software_design.md](software_design.md)(`D-*`), 구현 Step과 남은 작업은 [implementation_plan.md](implementation_plan.md)(`P-*`)에 있다.
> ID는 코드 주석이 참조하므로 바꾸지 않는다. 새 요구사항은 다음 번호로 추가한다.
>
> **변경 절차**: 새 구현은 이 문서 → 설계서 → 구현 계획서 순으로 먼저 고친 뒤 코드를 바꾼다.

**상태 표기**

| 상태 | 뜻 |
|---|---|
| 완료 | 코드와 자동 테스트에 반영됨(2026-12-03 `pytest` 434 통과·23 건너뜀, `ruff`·`mypy` 오류 0) |
| 완료 · 운영 확인 남음 | 코드는 끝났고, 실데이터·실제 외부 호출·서버 측정이 남음. 남은 일은 괄호의 `P-R*` |

## 1. 목적과 범위

AX-G AI는 의료진 화면(Bridge 서버)이 보낸 환자 EMR을 비식별 최소 문맥으로 바꾸고, 그 문맥과 출처가 확인된 임상
근거·규칙·DUR 목록으로 요약, 채팅 답변, 추천 의견(의심 진단·검사·협진·용량 참고·처방 점검)을 만드는 내부 API다.
결과는 의료진 참고용이며 처방을 지시하지 않는다.

같은 이미지를 `consumer` 프로필(R-F33)로 따로 띄우면 일반 사용자용 API가 된다. 처방전 이미지를 읽어 약·상병 코드를
출처 있는 목록과 대조해 쉬운 말로 설명하고(R-F35~R-F40), 건강 질문에 출처가 확인된 근거로 답한다(R-F34). 두 프로필은
같은 말뭉치·DUR·모델 서버를 공유하지만 프로세스·라우트·네트워크·비밀값은 섞이지 않는다(R-N16, R-N18).

의료진은 질문을 키보드 대신 음성으로 할 수 있다(R-F41~R-F46, 2026-12-02 요청 변경). 음성 입력은 설정으로 켜고 끄는
선택 기능이다. 이 API는 음성을 비식별화한 전사문으로만 돌려주고, 의사가 화면에서 전사문을 확인·수정한 뒤 Bridge가 기존
채팅·추천 API에 `question`으로 보낸다. STT 엔진은 OpenAI 전사 API가 기본이고, 같은 계약의 로컬 Whisper 서버(별도 GPU 서버)로
설정만 바꿔 교체한다.

**In scope**

- Bridge ↔ AI 내부 API(준비·요약·채팅·추천, SSE 스트리밍)
- EMR 비식별 변환과 환자 문맥 보관(메모리 또는 Redis)
- 임상 말뭉치 근거 인용, 규칙 평가(2단계), 용량 참고(3단계)
- 심평원 DUR 목록 기반 처방 점검
- 말뭉치·DUR·공개 약 정보 데이터의 오프라인 빌드·적재·버전 교체·롤백
- 답변 안전 장치(앞부분 점검, 문장 검증, 서버 블록)와 출시 게이트
- Linux Docker 배포(OpenAI 또는 자체 호스팅 vLLM·SGLang), 커밋별 로컬 배포 압축 파일
- 일반 사용자 API 프로필(`consumer`): 건강 질의응답, 처방전 이미지 분석(OCR 경계 포함), 공개 약·상병 정보, 전용 compose 구성
- 의료진 음성 질의 전사(`clinical` 프로필, 설정으로 켜고 끔): STT 경계(OpenAI 기본, OpenAI 호환 로컬 Whisper로 교체), 전사 후 결정적 정리와 전사문 비식별화, 배포 설정

**Out of scope**

- API 자체 인증·인가: 내부망 배치와 호출자(Bridge·앱 백엔드)가 맡는다(`tests/test_runtime_authentication.py`가 무인증 허용을 고정)
- 대화 이력 저장(호출자가 이력을 보낸다), 영속 감사 저장소
- 말뭉치 내용 작성·수정: YAML 원천(`text_data/`)과 `build_corpus.py`에서 한다. DB에서 직접 고치지 않는다
- 의료진 화면, 일반 사용자 앱 화면·BFF
- 예전 ai_health의 다국어 응답·번역, SOAP·PDF 챗봇
- 음성 입력 중 제외: 화자 분리(예전 ai_health는 LLM이 전사문을 추측으로 나눴다), 녹음 중 실시간·청크 전사(n-note 녹음 세션), 음성으로 답하기(TTS), 음성 질문을 받아 바로 답변까지 하는 결합 엔드포인트, 전사문 약품명 자동 교정, `consumer` 프로필 음성 입력(6절 확인 필요), 로컬 Whisper 서버 자체의 배포(별도 GPU 서버에서 운영자가 띄움), 키보드로 입력한 질문의 비식별화(Bridge 담당)
- 음성·전사문 저장: 이 API는 음성과 전사문을 보관하지 않는다
- 로컬 OCR 엔진: 엔진을 고르면 OCR 포트에 어댑터로 추가한다(6절 확인 필요)

## 2. 용어와 외부 계약

| 용어 | 뜻 |
|---|---|
| Bridge | EMR을 조회하고 사용자 인증·인가를 한 뒤 이 API를 호출하는 서버 |
| 환자 문맥 | 비식별 처리된 EMR 최소 문맥(`PreparedRawEmrContext`). 채팅·추천의 입력 |
| 말뭉치 | 근거 문단·규칙·개념(`text_data/corpus/*.jsonl`). PostgreSQL `corpus` 스키마에 릴리스 단위로 적재 |
| 인용 게이트 | 출처가 전부 A등급이고 원문이 확인됐으며 폐기되지 않은 항목만 쓰는 규칙(`corpus/gate.py`의 `is_citable`, DB `citable_evidence` 뷰) |
| DUR | 심평원 의약품안전사용서비스 목록(병용·연령·임부금기, 노인주의). PostgreSQL `dur` 스키마 |
| `medCode` | EMR 처방의 9자리 보험 제품코드. DUR 처방 점검의 조회 키 |
| Provider | OpenAI Responses API 또는 OpenAI 호환 Chat Completions 서버(vLLM·SGLang) |
| 모델 프로필 | 모델 성능에 따른 프롬프트·답변 방식(`AX_G_MODEL_PROFILE`). `compact`(작은 자체 모델) / `capable`(GPT·L1-30B) |
| DUR 점검 블록 | 서버가 DUR 판정 결과로 만든 고정 문장 `[처방 점검 — 심평원 DUR 목록]`. 모델이 쓰지 않는다 |
| 문장 검증 | 답변을 문장 단위로 이 요청의 자료와 코드로 대조하는 사후 검사(R-F27) |
| 출시 게이트 | 벤치마크 자동 지표가 하한선(`benchmarks/gates.json`)을 넘는지 보는 배포 전 검사(R-N12) |
| API 프로필 | `AX_G_API_PROFILE`. `clinical`(기본, `/internal/v1/...`) / `consumer`(`/v1/consumer/...`). 한 프로세스는 한 프로필의 라우트만 올린다 |
| OCR 경계 | 이미지 → 텍스트 포트(`OcrClient`). `openai`(배포 기본), `ncp_clova`, `none`(코드 기본, 꺼짐) |
| 처방전 분석 결과 | OCR 텍스트에서 코드로 뽑은 약(9자리 제품코드)·상병(KCD) 목록, DUR 점검 결과, 공개 약 정보, 요약. OCR 원문은 담지 않는다 |
| 공개 약·상병 데이터 | 심평원 약가마스터·상병마스터, 식약처 e약은요. PostgreSQL `drug_info` 스키마(R-F38) |
| STT 경계 | 음성 → 텍스트 포트(`SpeechToTextClient`). `AX_G_STT_PROVIDER`: `none`(코드 기본, 꺼짐) / `openai`(OpenAI 전사 API) / `openai_compatible`(같은 API 형식의 로컬 Whisper 서버) |
| 전사문 | STT 결과에서 알려진 환각 문구·반복 루프를 지우고(R-F43) 명시적 식별정보를 자리표시자로 바꾼(R-F46) 텍스트. 의사가 확인·수정하기 전의 입력 초안이며 이 API는 질문으로 쓰지 않는다 |

외부 계약: [contracts/bridge-ai-api-spec.md](contracts/bridge-ai-api-spec.md)(임상 API), [contracts/consumer-api-spec.md](contracts/consumer-api-spec.md)(일반 사용자 API),
[assessment_schema.md](assessment_schema.md)(추천 `assessment` 필드, 코드에서 생성).

## 3. 기능 요구사항

### 3.1 임상 API (`clinical` 프로필)

| ID | 요구사항 | 우선순위 | 수용 기준 또는 검증 | 상태 |
|---|---|---|---|---|
| R-F01 | `POST /internal/v1/patient-context/stream`은 EMR을 준비해 문맥을 저장한 뒤 `meta`(`status: ready`)를 보내고 최초 요약(한 줄 + 4~5줄, 새 추정 진단 없음)을 스트리밍한다 | 필수 | 스트림이 `done` 전에 실패하면 문맥 삭제. JSON 응답 엔드포인트는 없음(404). `tests/test_api.py` | 완료 |
| R-F02 | 바깥 `patient_id`와 `emr_payload.patient.patientId`가 다르면 거부한다. 준비 시작 시 같은 환자의 이전 문맥을 지운다 | 필수 | `403 PATIENT_MISMATCH`, 이전 문맥 없음. `tests/test_api.py`, `tests/adapters/test_main_bridge.py` | 완료 |
| R-F03 | EMR은 허용 목록(혈압·혈당·산소포화도·검사·처방·상병·계산 입력)과 식별자 키 재귀 제거를 거친 뒤에만 저장·전송한다. 이 변환은 한 곳에서만 한다 | 필수 | 식별자 키가 결과에 없음, 빈 목록 제외. `tests/adapters/test_main_bridge.py` | 완료 |
| R-F04 | 환자 문맥은 TTL(기본 12시간)·최대 개수(기본 1,000)로 프로세스 메모리에, 설정 시 Redis(키는 환자 ID SHA-256)에 보관한다. 대화 이력은 보관하지 않는다 | 필수 | 만료 후 `404 PATIENT_CONTEXT_NOT_READY`, Redis 작업 실패 `502 EMR_UNAVAILABLE`. `tests/adapters/test_redis_context_store.py`, `tests/test_api.py` | 완료 |
| R-F05 | `POST /internal/v1/clinical-chat/stream`은 준비된 문맥으로 질문에 답한다. `reference_record`는 선택(최대 12,000자) | 필수 | 허용되지 않은 필드 `400 INVALID_REQUEST`, SSE `meta`→`delta`…→`done`. `tests/test_api.py`, `tests/services/test_clinical_chat.py` | 완료 |
| R-F06 | `POST /internal/v1/emr-summary/stream`은 문맥을 저장하지 않고 EMR을 한 번 요약한다 | 필수 | `meta`에 근거 없음, 저장소 변화 없음. `tests/test_emr_summary.py` | 완료 |
| R-F07 | 질문과 관련된 근거 문단 중 인용 게이트를 통과한 것만 `meta.evidence`(번호·본문·검수 상태·출처·라이선스·지역·충돌)로 붙인다. 출처 우선순위는 국내 > 미국 > 유럽 > 그 밖. 근거가 없으면 필드를 생략한다 | 필수 | `[근거 n]`과 `evidence[].n` 일치, 미검수는 `AX_G_EVIDENCE_INCLUDE_UNREVIEWED`일 때만, 경고 문구 없음. `tests/services/test_clinical_evidence.py` | 완료 |
| R-F08 | 근거 검색은 PostgreSQL이 있으면 어휘(BM25) + 벡터(KURE-v1, pgvector) 하이브리드, 없으면 파일 말뭉치 어휘 검색을 쓰고 최소 관련도 하한을 둔다 | 필수 | DB 연결 실패 시 파일 검색으로 대체(경고 로그). `tests/corpus_store/test_postgres_store.py`(DB 필요) | 완료 |
| R-F09 | `AX_G_ATTRIBUTED_SOURCES_ONLY`(기본 true)이면 라이선스·제목이 있는 출처의 근거·규칙만 쓰고 출처 미확인 참조 SQLite는 끈다 | 필수 | `sources[].license` 존재, 참조 DB 미사용. `tests/test_config.py`, `tests/services/test_clinical_evidence.py` | 완료 |
| R-F10 | `POST /internal/v1/clinical-recommendations/stream`은 말뭉치 진단·검사·협진·추적 규칙을 EMR 사실·명시 소견·메모 추출 소견에 3값 논리로 평가해 `met`/`possible` 항목과 근거로 의견을 만든다 | 필수 | 항목 정렬·`possible` 상한(R-F30), 쓸 규칙이 없으면 `503 RECOMMENDATION_UNAVAILABLE`. `tests/services/test_clinical_recommendation.py`, `tests/test_clinical_recommendation_api.py` | 완료 |
| R-F11 | `GET /internal/v1/clinical-recommendations/findings`는 사용 가능한 소견 키·규칙 수·용량 규칙 약 목록을 반환한다 | 필수 | 규칙 없음 → 503. `tests/test_clinical_recommendation_api.py` | 완료 |
| R-F12 | `AX_G_CLINICAL_DOSES_ENABLED`이면 용량 규칙을 처방 약과 `dose_drugs`에 적용해 체중 공식·신기능 구간·1일 최대 대조 결과를 `dose_assessments`로 반환한다. 입력이 없으면 추정하지 않는다 | 선택(기본 꺼짐) | `eval` 미사용, 18세 미만·나이 미상은 계산 안 함, 입력 없음 → `missing`. `tests/services/test_clinical_dosing.py` | 완료 |
| R-F13 | 현재 처방은 `medCode` 제품코드 일치로만 DUR 병용·연령·임부금기, 노인주의를 점검하고 목록에 없는 코드는 `unmapped`로 돌려준다 | 필수 | 이름으로 처방을 추정하지 않음, DB·활성 데이터셋이 없으면 `medication_alerts` 생략. `tests/services/test_dur_check.py` | 완료(노인 기준 나이·추가 목록은 P-R03·P-R04) |
| R-F14 | 질문에 적힌 추가 약은 단일 성분의 성분명(영문 염 제외 이름, 한글 성분명)으로 찾아 그 성분의 모든 제형 코드를 `proposed: true`로 함께 점검한다. 이미 복용 중인 성분(복합제는 구성 성분 단위)은 건너뛴다. 복합제·여러 성분을 가리키는 이름은 인식하지 않는다 | 필수 | "알렌드론산" → alendronate 4개 코드. `tests/services/test_dur_check.py`, [dur_name_matching_review.md](dur_name_matching_review.md) | 완료(약사 검토 반영은 P-R02) |
| R-F15 | 질문·메모에 명시된 사실(임신 여부, 상태 변화 표현)과 추천·검사 의도는 LLM 없이 규칙으로 판정한다. 메모와 질문이 다르면 적용하지 않고 `finding_conflicts`로 돌려준다 | 필수 | "임신 여부 확인"은 판정하지 않음. `tests/services/test_question_facts.py` | 완료 |
| R-F16 | BMI·체표면적·CrCl·CKD-EPI 2021 eGFR을 결정적으로 계산해 문맥과 규칙에 쓰고, 입력이 부족하면 필요한 입력을 안내한다 | 필수 | `tests/services/test_clinical_calculations.py` | 완료 |
| R-F17 | EMR 검사·처방·상병을 말뭉치 개념과 사이트 코드 매핑으로 규칙 사실로 바꾸고, 매핑 실패는 `mapping_issues`로 돌려준다. 날짜가 있는 시계열 검사값에서 추이 변수(`SCr_rise_mg_dl_48h`, `SCr_rise_pct_7d`, `SCr_rise_pct_4wk`, `Na_rise_24h`, `eGFR_change_pct`, `UACR_ratio_to_prior`, `eGFR_decline_per_year`, `FPG_confirmed_count_ge126`)를 결정적으로 계산하고, 비교할 이전 값이 없으면 계산하지 않는다(`missing`) | 필수 | 단위 불일치·범위 밖 값은 사실로 쓰지 않음, 기간 밖·날짜 없는 값은 추이에 쓰지 않음. `tests/services/test_emr_mapping.py` | 완료(병원 코드표는 P-R06) |
| R-F18 | 말뭉치 릴리스와 DUR 데이터셋은 적재마다 새 버전으로 넣고 검증 후 원자적으로 활성화하며, 이전 버전 활성화로 롤백한다. 실행 중인 서버는 재시작 없이 새 활성 버전을 반영한다 | 필수 | 요청 하나는 한 스냅샷만 사용. `tests/corpus_store/test_live_corpus.py`, `tests/test_corpus_snapshot.py`, `tests/corpus_store/test_postgres_store.py` | 완료 |
| R-F19 | DB 스키마 변경은 번호 붙은 SQL 마이그레이션으로 순서대로, 한 번만, 실패 시 원상태로 적용한다 | 필수 | 동시 기동 시 중복 적용 없음. `tests/test_migrations.py` | 완료 |
| R-F20 | 기존 약품·상병 Pickle을 허용 opcode 검사 후 읽기 전용 참조 SQLite로 변환한다 | 선택 | 허용되지 않은 Pickle 거부. `tests/test_reference_data.py`, [reference_data_sqlite.md](reference_data_sqlite.md) | 완료 |
| R-F21 | Provider는 `openai`(Responses, `store: false`)와 `openai_compatible`(Chat Completions) 중 설정으로 고른다. `openai_compatible`은 `OPENAI_*` 값을 읽지 않는다 | 필수 | `tests/adapters/test_openai.py`, `tests/test_config.py` | 완료 |
| R-F22 | 도메인 예외는 정해진 오류 코드(400·403·404·502·503·500)로만 응답한다. 스트림은 첫 delta 전 실패를 JSON 오류로, 이후 실패를 `error` 이벤트로 보내며 `done`을 보내지 않는다 | 필수 | Provider 원문 오류·API Key가 응답에 없음. `tests/test_api.py` | 완료 |
| R-F23 | 모델 프로필(`compact`·`capable`)과 모델별 Provider 설정을 고를 수 있다: 샘플링 온도, 반복 억제(`extra_body`), 지시문 앞 신원 문장, 사고를 끌 작업 목록(`AI_NO_THINKING_OPERATIONS`). 배포 스크립트는 모델별 권장값과 적용 결과를 출력한다. OpenAI 사고량 기본은 `low` | 필수 | OpenAI Provider에 자체 모델 전용 값이면 기동 거부, 지정 작업만 `enable_thinking=false`. `tests/test_config.py`, `tests/adapters/test_openai.py` | 완료(OpenAI 경로 품질은 P-R12) |
| R-F24 | Provider에 보내는 데이터는 한국어 항목 이름(기본; `AX_G_PROMPT_DATA_LABELS=english`는 비교용)으로 쓰고 내부 식별자는 뺀다. 처방일 없는 처방은 `처방(처방일 기록 없음)` 묶음으로, 측정 시점 없는 혈당은 `측정 시점: 기록 없음`으로 명시한다. 저장된 EMR은 바꾸지 않고, 규칙 문구에 환자처럼 보이는 예시 수치를 두지 않는다 | 필수 | `tests/test_prompt_data_labels.py` | 완료 |
| R-F25 | DUR 판정은 서버가 만든 DUR 점검 블록으로만 표시하고 채팅·추천 답변 끝에 붙인다. `compact`는 본문의 DUR 판단을 막고, `capable`은 DUR 사유·근거 범위의 설명과 근거를 붙인 검토 선택지만 허용한다. DUR만 묻는 질문은 블록을 즉시 보내고(근거 검색 없음), `capable`은 사고 없는 짧은 해설(다섯 문장 이내)을 잇는다. 해설이 실패하면 블록만으로 정상 종료한다 | 필수 | 반대 결론·"안전하다"·처방 변경 명령형 없음. `tests/services/test_answer_review.py`, `tests/test_clinical_recommendation_api.py` | 완료 |
| R-F26 | 답변 앞부분이 질문 되풀이뿐이거나 JSON이면 첫 조각 전에 한 번 다시 요청하고, 두 번 모두 쓸 수 없으면 200으로 고정 안내 문장을 보낸다(DUR 블록이 붙으면 포함). Provider 호출 실패는 `502 AI_PROVIDER_UNAVAILABLE` | 필수 | `tests/services/test_answer_review.py` | 완료 |
| R-F27 | 모든 답변 스트림은 문장 단위로 이 요청의 자료(EMR·규칙 평가·근거·질문·메모)와 대조한다: 자료에 없는 날짜, 자료에 없는 환자 수치(임상 단위; 기준값·계산한 차이 제외), 측정 시점 없는 혈당의 공복·식후 단정, 처방일 없는 처방의 날짜, 처방 명령형 지시. 첫 문장(공백만 있는 줄 제외)이 걸리면 한 번 다시 요청하고, 이후 걸린 문장은 빼고 생략 안내를 붙이며, 통과 문장이 없으면 고정 안내 문장을 보낸다 | 필수 | 위반 종류별·재요청·제거·안내 정책 테스트(빈 줄로 시작하는 답변 포함). 판단 적절성·누락은 대상 아님. `tests/services/test_answer_verification.py` | 완료 |
| R-F28 | 채팅의 규칙 결과는 질문 의도에 따라 싣는다: 진단·검사·협진 질문은 규칙 항목 전체, 약·처방·임신·용량 질문은 DUR·용량 결과만, 그 밖의 질문은 현재 처방의 DUR 경고만 | 필수 | `tests/test_clinical_recommendation_api.py`, `tests/services/test_question_facts.py` | 완료 |
| R-F29 | 요약(환자 준비·1회 요약)은 코드가 EMR에서 만든 `[기록 — 진단·처방]` 블록으로 끝난다: 진단(이름·코드), 처방(약품명·1회 용량·1일 횟수·처방일 또는 '처방일 기록 없음'). 빈 목록은 '기록 없음', 전달되지 않은 항목은 쓰지 않는다. 모델은 목록을 다시 나열하지 않고 상태·변화를 요약한다 | 필수 | `tests/services/test_answer_review.py`, 출시 게이트 `summary_emr_value_mention` | 완료 |
| R-F30 | 추천 규칙 평가에 싣는 `possible` 항목 수와 규칙 근거 문단 수의 상한을 설정으로 바꿀 수 있다(`AX_G_RECOMMENDATION_MAX_POSSIBLE` 기본 12, `AX_G_RECOMMENDATION_MAX_EVIDENCE` 기본 10). 기본값은 벤치마크·게이트 비교 후에만 바꾼다 | 선택 | `tests/test_config.py`, `tests/services/test_clinical_recommendation.py`. 6·6 실험은 효과 없어 기본값 유지(P-R14) | 완료 |
| R-F31 | 자체 모델이 사고만으로 출력 한도를 다 써 답을 만들지 못하면 502 대신 같은 요청을 사고 없이 한 번 다시 보낸다 | 필수 | `tests/adapters/test_openai.py`. 서버 추천 30건 502 없음(2026-11-27) | 완료 |
| R-F32 | 자체 모델(SGLang)은 사고 길이 상한(`AI_THINKING_BUDGET` 토큰)을 둘 수 있다. 상한에 이르면 사고를 닫고 답을 쓴다. 기본은 꺼짐이며 값은 벤치마크·게이트로 정한다 | 선택 | `tests/adapters/test_openai.py`, `tests/test_config.py` | 완료 · 운영 확인 남음(효과 측정 P-R14) |

### 3.2 일반 사용자 API (`consumer` 프로필)

| ID | 요구사항 | 우선순위 | 수용 기준 또는 검증 | 상태 |
|---|---|---|---|---|
| R-F33 | `AX_G_API_PROFILE`로 프로세스마다 프로필 하나를 고른다. `clinical`(기본)은 `/internal/v1/...`만, `consumer`는 `/v1/consumer/...`만 올리고 둘 다 `/health`·`/ready`를 둔다. `consumer`는 환자 문맥 저장소와 EMR 변환기를 만들지 않으며 `AX_G_PATIENT_CONTEXT_REDIS_URL`이 있으면 기동을 거부한다. fail-closed 앱도 고른 프로필의 라우트만 둔다 | 필수 | 다른 프로필 경로 404, 기본값은 기존 clinical 앱(`/ready` 불변). `tests/test_consumer_api.py`, `tests/test_config.py`, `tests/test_runtime.py` | 완료 |
| R-F34 | `POST /v1/consumer/health-chat/stream`은 질문(최대 2,000자)과 선택 이력(최대 10턴·턴당 2,000자, `user`/`assistant`)에 답한다. 인용 게이트를 통과한 근거만 `meta.evidence`로 붙이고, 진단·처방 변경을 지시하지 않는 쉬운 한국어 답을 R-F26·R-F27과 같은 검사를 거쳐 보낸다. 이력은 저장하지 않는다 | 필수 | 허용되지 않은 필드 400, SSE `meta`→`delta`…→`done`, 처방 명령형 문장 제거. `tests/test_consumer_api.py`, `tests/services/test_consumer_health.py` | 완료(실제 모델 품질은 P-R15) |
| R-F35 | `POST /v1/consumer/prescription-analysis/stream`은 처방전 이미지(JSON `image_base64`, JPEG·PNG, 기본 최대 10MB)와 선택 입력(나이·성별·임신)을 받아 OCR → 코드 추출·대조(R-F36) → DUR 점검 → 쉬운 설명 순으로 처리한다. `meta.prescription`에 분석 결과, `meta.evidence`에 근거를 싣고, 설명 끝에 인식 결과 블록과 DUR 블록을 붙인다. Provider에는 OCR 원문이 아니라 분석 결과만 보낸다 | 필수 | 형식·크기·서명 오류 400, OCR 꺼짐 `503 OCR_UNAVAILABLE`, OCR 실패 `502 OCR_FAILED`, 코드 없음 `422 PRESCRIPTION_NOT_READABLE`. `tests/test_consumer_api.py`, `tests/services/test_prescription.py` | 완료 |
| R-F36 | 처방전 코드 추출과 대조는 결정적 규칙으로만 한다: 앞뒤가 숫자가 아닌 9자리 숫자는 약 후보, 영문 대문자 1자 + 숫자 2~4자리(소수점 허용)는 상병 후보(중복 제거, 약 30·상병 10개 상한). 약 후보는 DUR 제품표와 일치할 때만 `medicines`, 나머지는 `unmapped_codes`. 참조 SQLite는 `AX_G_ATTRIBUTED_SOURCES_ONLY=false`일 때만 보강에 쓴다. 모델 출력은 이 목록을 바꿀 수 없다 | 필수 | 13자리 주민번호·10~11자리 전화번호에서 약 코드를 뽑지 않음. `tests/services/test_prescription.py` | 완료 |
| R-F37 | OCR은 포트(`OcrClient`) 뒤에 두고 `AX_G_OCR_PROVIDER`(`none` 코드 기본 / `openai` / `ncp_clova`)로 고른다. `openai`는 비전 모델(`AX_G_OCR_MODEL`, 기본 `gpt-5-mini`)에 글자를 그대로 옮겨 적게 하고(교정·추측 금지), 키는 `AX_G_OCR_SECRET` 또는 `OPENAI_API_KEY`. 키가 없으면 경고 후 OCR만 끈다. 이미지·OCR 원문은 디스크·로그·응답에 남기지 않는다. 제한 시간을 두고 재시도하지 않으며 비밀값을 로그·오류에 쓰지 않는다 | 필수 | `ncp_clova` 필수값 누락 시 기동 거부, `openai` 키 없음 → 503. 형식 오류·HTTP 오류·시간 초과·잘린 응답·거부 → `OcrFailedError`. `tests/adapters/test_ncp_ocr.py`, `tests/adapters/test_openai_ocr.py`, `tests/test_config.py` | 완료 · 운영 확인 남음(실제 호출·인식률 P-R15) |
| R-F38 | 출처 있는 공개 약·상병 데이터(심평원 약가마스터 의약품표준코드·상병마스터 — 공공누리 제1유형, 식약처 e약은요 — 이용허락범위 제한 없음)를 PostgreSQL `drug_info` 스키마에 데이터셋 단위로 적재한다. 운영자가 원본을 `drug_info/`에 두면(e약은요는 받기 도구 제공) `ax-g-ai-build-drug-info`가 검증된 스냅샷을, `ax-g-ai-load-drug-info`가 적재·활성화를 한다. 원천 일부만 있어도 되고, 스냅샷이 없으면 적재기는 건너뛴다. 행마다 원천을 추적할 수 있다 | 필수 | 열 이름이 다르면 빌드 실패, 9자리 아닌 코드 제외 건수 보고, HTML 태그 제거, 내용 해시로 재적재 방지, 활성 전환은 한 트랜잭션. `tests/drug_info_store/` | 완료 · 운영 확인 남음(원본 미적재, P-R15) |
| R-F39 | 처방전 분석은 확인한 약마다 R-F38 데이터(제품코드 → 품목기준코드 → e약은요)의 효능·사용법·주의사항·상호작용·부작용을, 상병에는 상병마스터 한글명을 붙인다. 출처 표시 전용 설정에서도 쓰며, 사용한 원천은 `meta.prescription.sources`, 약마다 `info_source`로 표시한다. AI 입력과 답변 검증 사실에도 같은 내용이 들어간다. e약은요에 없는 약은 이름·성분만 쓴다 | 필수 | 데이터 없을 때 기존 동작 유지. `tests/services/test_prescription.py`, `tests/services/test_drug_info.py`, `tests/test_consumer_api.py` | 완료 · 운영 확인 남음(실데이터 일치율 P-R15) |
| R-F40 | 처방전 분석 요약은 서버가 데이터로 만든다: `meta.prescription.summary`(약마다 이름과 용도 한 줄 — e약은요 효능 첫 문장, 확인 못한 코드 수, DUR 경고 수·종류)를 `meta`로 먼저 보내고 `[처방전 인식 결과]` 블록의 약 줄에도 용도를 붙인다. 요약용 AI 추가 호출은 없고, 건강 질의응답에는 요약을 붙이지 않는다 | 필수 | 요약 항목이 분석 결과와 일치, 용도 없는 약은 용도 생략, AI 호출 1회. `tests/services/test_prescription.py`, `tests/test_consumer_api.py` | 완료 |

### 3.3 의료진 음성 입력 (`clinical` 프로필, 선택 기능)

| ID | 요구사항 | 우선순위 | 수용 기준 또는 검증 | 상태 |
|---|---|---|---|---|
| R-F41 | 음성 입력은 `AX_G_STT_PROVIDER`로 켜고 끄며 엔진을 고른다: `none`(코드 기본, 꺼짐), `openai`(OpenAI 전사 API, 모델 `AX_G_STT_MODEL` 기본 `gpt-4o-transcribe`, 키 `AX_G_STT_SECRET` 또는 `OPENAI_API_KEY`), `openai_compatible`(로컬 Whisper 서버, `AX_G_STT_URL`·`AX_G_STT_MODEL` 필수, 키 선택). 엔진을 바꿔도 API 계약·후처리는 같다. `openai`인데 키가 없으면 경고 후 STT만 끈다. `/ready`는 `stt`(`disabled`·`configured`)를 보고하며 STT 상태는 `ready` 판정에 영향을 주지 않는다 | 필수 | `openai_compatible` 필수값 누락 → 기동 거부(fail-closed 앱), 꺼짐·키 없음 → 전사 API 503. 같은 가짜 서버 응답으로 두 엔진이 같은 결과. `tests/test_config.py`, `tests/adapters/test_openai_stt.py`, `tests/test_transcription_api.py` | 완료 · 운영 확인 남음(실제 OpenAI·GPU 서버 호출과 인식 품질, P-R16) |
| R-F42 | `POST /internal/v1/transcriptions`는 JSON(`audio_base64`, `audio_format`: `webm`·`ogg`·`wav`·`mp3`·`m4a`·`mp4`·`flac`, 선택 `language` 기본 `ko`)을 받아 비식별화한 전사문을 JSON(`text`, `language`, `provider`, `model`, `removed_segments`, `redaction_count`)으로 돌려준다. 비식별화 전 전사문은 응답에 넣지 않는다. SSE가 아니며 환자 문맥을 읽거나 저장하지 않고, 전사문으로 답변을 만들지 않는다 | 필수 | 허용되지 않은 필드·base64 오류·형식 서명 불일치·크기 초과(`AX_G_STT_MAX_AUDIO_BYTES`, 기본 10MB, 상한 25MB) → `400 INVALID_AUDIO`, STT 꺼짐 → `503 STT_UNAVAILABLE`, 엔진 오류·시간 초과 → `502 STT_FAILED`, 정리 후 빈 전사문 → `422 SPEECH_NOT_RECOGNIZED`. 엔진 원문 오류·키는 응답에 없음. `tests/test_transcription_api.py` | 완료 |
| R-F43 | 전사문 정리는 코드로만 한다: 공백·문장부호를 뺀 문장 **전체**가 알려진 방송·자막 문구 목록과 일치할 때만 그 문장을 지우고, 같은 문장 3회 이상 연속·같은 단어 6회 이상 연속은 한 번만 남긴다. 그 밖의 글자(약품명·숫자·단위 포함)는 바꾸지 않으며, 지운 수를 `removed_segments`로 돌려준다 | 필수 | "혈압은 좋아요, 아스피린 용량 확인 부탁해요"·"컨디션 좋아요 내일 아침 CBC 다시 부탁드립니다"가 그대로 남음(n-note 필터는 둘 다 지웠다), "시청해 주셔서 감사합니다"만 있는 전사문 → 422. `tests/services/test_speech.py` | 완료 |
| R-F44 | STT 요청에 의사 질의 어휘(약품 성분명·검사 약어 등) 문맥 힌트를 붙인다. 기본값은 코드의 프롬프트 모듈에 두고 `AX_G_STT_PROMPT`로 바꾸며, 환자 정보는 넣지 않는다. 힌트를 바꾸는 것은 모델 품질 변경이므로 STT 평가(5절) 결과와 함께 바꾼다 | 필수 | 길이 상한 초과 설정 → 기동 거부, 요청에 힌트 포함, 환자 문맥 미사용. `tests/test_config.py`, `tests/adapters/test_openai_stt.py` | 완료 · 운영 확인 남음(실제 OpenAI·GPU 서버 호출과 인식 품질, P-R16) |
| R-F45 | (보류) 이 API 안의 음성 전처리(16kHz WAV 변환·에너지 기반 말소리 검출). 형식 변환은 후처리로 대신할 수 없지만 로컬 Whisper 서버(GPU 서버)의 디코딩이나 Bridge 녹음 형식으로 해결할 수 있고, 무음 환각은 R-F43 후처리와 의사 확인 단계로 막는다(사용자 결정 2026-12-03). GPU 서버에서 브라우저 녹음 형식이 전사되지 않거나 무음 환각이 평가(P-R16)에서 문제가 되면 다시 연다 | 보류 | 재개 시 수용 기준: 무음·일정한 잡음 → 엔진 호출 없이 422, 짧은 발화(2초 안팎) 통과, 길이 상한은 디코딩 도중 검사 | 보류 |
| R-F46 | 음성 경로의 전사문만 이 API가 비식별화한다(키보드 질문은 Bridge 담당). 규칙(결정적, 외부 호출 없음)으로 주민등록번호·전화번호(숫자·한글로 읽은 번호)·이메일·이름표가 붙은 등록번호·생년월일·이름(`성함은 …`, `환자명 …`)·호칭이 붙은 이름(`김철수님`, `홍길동 씨`)을 `[주민등록번호]`·`[전화번호]`·`[이메일]`·`[등록번호]`·`[생년월일]`·`[이름]` 자리표시자로 바꾸고 바꾼 수를 돌려준다. 직함·호칭(`선생님`, `교수님`, `박사님` 등)과 약품명·검사명·수치는 바꾸지 않는다 | 필수 | 식별정보 종류별 치환, "성분 이름은 심바스타틴"·"정맥주사"·"김 교수님"·"아스피린 100mg"·검사 수치 보존. 비식별화가 실패하면 전사문을 돌려주지 않는다(502 `STT_FAILED`). `tests/services/test_speech.py`, `tests/test_transcription_api.py` | 완료 |

## 4. 비기능 요구사항

| ID | 요구사항 | 우선순위 | 수용 기준 또는 검증 | 상태 |
|---|---|---|---|---|
| R-N01 | 모든 엔드포인트는 비동기이고 Provider 대기 중 `/health`가 지연되지 않는다. Provider 호출은 연결 풀과 재시도(`AI_MAX_RETRIES`, 기본 2)를 쓴다 | 필수 | `tests/test_api.py`, `tests/adapters/test_openai.py` | 완료 |
| R-N02 | 로그에 요청 본문·EMR·질문·답변을 쓰지 않는다. `X-Request-ID`를 생성·반환하고 실패 로그에 남긴다 | 필수 | `tests/test_api.py` | 완료 |
| R-N03 | 설정은 시작 시 검증하고 잘못되면 fail-closed 앱(오류만 응답)으로 뜬다. 오류 로그에는 필드명·사유만 쓴다 | 필수 | `tests/test_config.py`, `tests/test_runtime.py` | 완료 |
| R-N04 | 함께 기동할 때 PostgreSQL·Redis 연결을 `AX_G_DEPENDENCY_STARTUP_WAIT_SECONDS` 동안 다시 시도하고, 실패하면 파일 말뭉치·메모리 저장소로 대체한다 | 필수 | `tests/adapters/test_redis_context_store.py`, `tests/test_runtime.py` | 완료 |
| R-N05 | 의존 방향은 `corpus`·`jsonl` ← `services` ← `adapters`·저장소 ← `api`·`runtime` 한 방향이고, 오프라인 적재기는 요청 경로 코드를 import하지 않는다 | 필수 | `tests/test_architecture.py`, `mypy` 오류 0 | 완료 |
| R-N06 | 결정적 규칙(인용 게이트, 규칙 평가, 용량 계산, DUR, 질문 사실, 처방전 코드 대조)은 코드로 판정하며 모델 출력이 바꿀 수 없다 | 필수 | 서비스 단위 테스트. 모델은 판정 결과를 받아 문장만 쓴다 | 완료 |
| R-N07 | 질문 문장은 내부망 임베딩 서버로만 보낸다. Provider로 가는 내용은 비식별 EMR과 Bridge가 관리하는 질문·메모뿐이다 | 필수 | `compose.yaml` 네트워크, [current_architecture.md](current_architecture.md) 보안 표 | 완료 |
| R-N08 | Linux Docker 이미지로 배포하고 OpenAI·vLLM·SGLang 구성과 선택 Redis·다중 워커·추적을 compose로 고른다. 추적 본문 기록(`AI_TRACE_CONTENT`)은 셸 값으로 켜며 기본 false | 필수 | [linux_docker_build.md](linux_docker_build.md), `docker compose … config` | 완료 |
| R-N09 | 화면·응답에 미검수·참고용 경고 문구를 넣지 않고 출처로 근거를 밝힌다. `review_status`는 데이터로만 둔다 | 필수 | `tests/services/test_clinical_evidence.py`, `tests/services/test_assessment_schema.py` | 완료 |
| R-N10 | 정상 완료한 스트림은 항상 `done`으로 끝나고 준비 스트림 뒤에도 문맥이 남는다. 중간에 버린 Provider 스트림(재요청·연결 끊김)은 멈추지 않고 정리되며 Provider 요청도 끊긴다 | 필수 | cancel scope 회귀 테스트, 실제 어댑터 중간 종료 후 재요청 테스트. `tests/test_api.py`, `tests/adapters/test_openai.py` | 완료 |
| R-N11 | 답변 품질 사건을 본문 없이 로그로 남긴다: `answer_verified`, `provider_answer_rejected`, `provider_answer_fallback`, `dur_commentary_skipped`, `server_answer` | 필수 | 로그에 원문 없음. `tests/services/test_answer_verification.py` | 완료 |
| R-N12 | 모델·프롬프트·설정 변경 전 벤치마크 자동 지표가 출시 게이트 하한선을 넘어야 한다. `block` 미달이면 불합격(배치 스크립트 종료 코드 3), `warn`은 표시만. 사람 판정을 대신하지 않는다. 결과는 업무마다 바로 기록한다 | 필수 | `tests/benchmark/test_gate.py`, [benchmarks/README.md](../benchmarks/README.md). 2026-11-26 서버 실행 합격(P-R10) | 완료 |
| R-N13 | Provider 호출마다 작업 이름별 사용량(입력·출력 토큰, 있으면 사고 토큰)을 본문 없이 로그로 남긴다(`provider_usage`) | 필수 | `tests/adapters/test_openai.py` | 완료 |
| R-N14 | 답변 스트림은 검증을 통과한 텍스트를 작은 조각으로 나눠 일정 간격으로 보낸다(`AX_G_STREAM_CHUNK_CHARS` 기본 4자, `AX_G_STREAM_CHUNK_INTERVAL_MS` 기본 25ms, 0자면 끔). 검증 전 텍스트는 보내지 않고, 간격 중에도 생성·검증은 계속된다. 첫 조각은 기다리지 않고, 한 텍스트의 분할 시간은 1초 이하이며, 쌓이면 간격을 줄인다. SSE 형식은 바꾸지 않는다 | 필수 | 이어 붙인 답변·`done`·`error`가 끔과 같음. `tests/test_api.py`, `tests/test_config.py` | 완료(Bridge 공유는 P-R11) |
| R-N15 | 개발 PC에서 배포 대상 경로를 바꾼 커밋마다 그 커밋 내용 그대로(미커밋 변경 제외) 배포 압축 파일을 로컬에 만든다. 외부로 올리지 않고, 백그라운드로 하나씩 빌드하며, 최근 N개(기본 3)만 남긴다. 끌 수 있다 | 선택(설치한 PC만) | 파일명에 커밋 SHA, `.sha256` 동봉, `verify-deployment.sh` 통과. 작은 구성 빌드 확인(2026-11-30) | 완료 |
| R-N16 | `consumer` 프로필은 별도 compose 서비스(`compose.consumer.yaml`, 같은 이미지)로 띄운다. 전용 네트워크(`consumer-ingress`·`consumer-egress`·`consumer-inference`·`consumer-data`)에만 연결해 임상 API·Redis·Bridge와 경로가 없게 하고, `env_file` 없이 필요한 비밀값만 넘긴다. 호스트 포트 기본 바인딩은 `127.0.0.1` | 필수 | `tests/test_compose_consumer.py`, `docker compose -f compose.yaml -f compose.consumer.yaml config` | 완료 |
| R-N17 | `consumer`의 개인정보 최소화: Provider에는 질문·이력·분석 결과·근거만 보내고 OCR 원문은 보내지 않는다. 로그에는 이미지·OCR 원문·코드·질문 없이 건수·소요 시간·오류 종류·토큰 수만 남긴다. 검증 실패도 입력 값 없이 위치·유형만 남긴다 | 필수 | `tests/test_consumer_api.py`, `tests/services/test_consumer_health.py` | 완료 |
| R-N18 | `consumer` 모듈(`consumer_api`, `services/consumer_health`, `services/prescription`, `prompts/consumer`)은 EMR 변환기·환자 문맥 저장소·임상 채팅·임상 API 모듈을 import하지 않는다. 공용 SSE 전송(`edge`)과 검증 답변 스트림(`services/answer_stream`)은 임상 API 동작을 바꾸지 않는다 | 필수 | `tests/test_architecture.py`, 전체 회귀 | 완료 |
| R-N19 | 음성 입력의 개인정보 최소화: 음성·전사문은 디스크·로그·추적 본문에 쓰지 않고, 응답에는 비식별화한 전사문만 담는다. 로그는 엔진·모델·음성 바이트 수·소요 시간·글자 수·지운 수·오류 분류만 남긴다(`stt_usage`, `stt_failed`). 엔진 요청은 제한 시간(`AX_G_STT_TIMEOUT_SECONDS`, 기본 30초)을 두고 재시도하지 않는다. `AX_G_STT_REQUIRE_LOCAL=true`이면 `openai` 설정을 기동 거부한다 | 필수 | 로그·예외 메시지에 전사문·키 없음, 로컬 강제 + `openai` → fail-closed. `tests/adapters/test_openai_stt.py`, `tests/test_transcription_api.py`, `tests/test_config.py` | 완료 |
| R-N20 | STT가 꺼져 있으면 기존 임상 API의 동작과 응답은 그대로다(`/ready`에 `stt: disabled` 필드만 추가). STT 서비스 모듈은 EMR 변환기·환자 문맥 저장소·답변 생성 모듈을 import하지 않으며 STT 엔진 장애가 다른 엔드포인트에 영향을 주지 않는다 | 필수 | 전체 회귀, `tests/test_architecture.py` | 완료 |

## 5. AI·확률적 기능의 평가 기준

| 기능 | 입력·출력 계약 | 현재 검증 | 상태 |
|---|---|---|---|
| 최초 요약 | 고정 지시 + 비식별 EMR → 한 줄 + 4~5줄 | 문장 검증, 앞부분 점검, 기록 블록, 게이트(중요 EMR 값 언급 ≥ 90%). 서버 96.0%(2026-11-26) | 자동 지표 합격. 사람 판정 기준 **확인 필요** |
| 채팅·추천 문장 | 판정 결과·근거 → 한국어 답변, `[근거 n]` | 문장 검증, 게이트(채팅 언급 ≥ 95%, 추천 DUR·임신 자동 대조 100%), 4개 질문 반복 실험 | 자동 지표 합격. 사람 판정·judge **확인 필요** |
| 메모 소견 추출 | `clinical_note` → 알려진 소견 키만 | 모르는 키 무시, 명시 `findings` 우선 | 추출 정확도 기준 **확인 필요** |
| 근거 검색 | 질문 → 상위 근거(하한 적용) | 285문단 말뭉치에서 하한·가중치 보정(2026-11-10, [clinical_corpus_postgres.md](clinical_corpus_postgres.md)) | 질문 평가 세트 확대 필요(P-R08) |
| 일반 사용자 답변 | 질문·이력·근거 → 쉬운 답 / 분석 결과 → 약·상병 설명 | 문장 검증, 앞부분 점검, 서버 블록 | 평가셋·합격 기준 없음, 게이트 대상 아님 **확인 필요**(P-R15) |
| OCR | 처방전 이미지 → 텍스트 | 코드 추출·대조는 결정적(R-F36). 비전 모델이 숫자를 "교정"하거나 지어낼 수 있으므로 DUR 표에 있는 코드만 약으로 쓴다 | 표본 이미지로 엔진별 코드 인식률 측정 **확인 필요**(P-R15) |
| STT | 의사 음성 질의 → 전사문(R-F41~R-F45) | 정리는 결정적(R-F43). 오인식 방어는 의사가 전사문을 확인·수정한 뒤 보내는 흐름이다(Bridge 화면). 평가셋: 합성 또는 동의받은 음성 + 참조 전사문. 지표: 문자 오류율(CER), 약품명·검사 약어 재현율, 숫자·단위 일치율, 무음 클립 환각 발생 수, 지연 시간. 엔진(OpenAI·로컬 Whisper)과 문맥 힌트를 같은 평가셋으로 비교 | 평가셋·합격 기준 **확인 필요**(P-R16). 미달 시 엔진·힌트를 기본값으로 채택하지 않는다 |

## 6. 가정, 확인 필요, 승인 필요

| 구분 | 항목 |
|---|---|
| 가정 | Bridge가 호출자 인증·인가, 같은 환자 준비 요청의 직렬화, 질문·메모의 식별정보 관리를 맡는다 |
| 가정 | `consumer` API는 앱 백엔드만 호출하며, 백엔드가 사용자 인증·인가·요청 제한과 이력 관리를 맡는다 |
| 가정 | `/health`는 프로세스 응답만, `/ready`는 AI 설정·Redis·말뭉치 DB(consumer는 OCR·공개 약 데이터 포함)를 보고하되 Provider 실제 연결은 확인하지 않는다(`tests/test_readiness.py`) |
| 가정 | e약은요는 주로 일반의약품이라 전문의약품은 효능 정보가 없을 수 있다. 의약품 제품 허가정보 추가는 후속 검토(P-R15) |
| 사실 | 처방전 OCR 엔진은 OpenAI 비전 모델(사용자 결정 2026-12-01). 엔진은 고정하지 않는다(NCP 어댑터 유지) |
| 사실 | 약 정보·상병명 원천은 약가마스터·상병마스터·e약은요(사용자 결정 2026-12-01). 이용 조건은 공공데이터포털 상세 페이지에서 확인 |
| 사실 | 처방전 요약은 데이터 요약을 `meta`로 먼저 보내고 AI 요약 호출은 하지 않는다(사용자 결정 2026-12-01) |
| 사실 | 처방전 이미지의 외부 OCR 전송은 예전 서비스에서 처리하던 것이라 승인된 것으로 간주(2026-12-01). 엔진을 바꾸면 다시 확인(One-way) |
| 확인 필요 | DUR 이름 매칭의 같은 성분 표기 21개·염 단어·제외 단어 — 약사 검토([dur_name_matching_review.md](dur_name_matching_review.md) 7절, P-R02) |
| 확인 필요 | 노인주의 기준 나이(65세)의 공고 원문 대조(P-R03), DUR 용량주의·투여기간주의 원본 파일 확보(P-R04) |
| 확인 필요 | 말뭉치 규칙·문단 전부 `draft` — 의료진 검수 일정(P-R05) |
| 확인 필요 | 기준 정의가 원문에서 정해지지 않은 추이 변수: `SCr_rise_pct`(AKD 기저값의 기간), `weight_loss_pct`(비교 기간), `HBsAg_positive_months`(정성 결과 — 수치 검사값 경로로 들어오지 않음). 계산하지 않아 `missing`으로 남는다 |
| 가정 | 추이 계산의 eGFR 시계열은 검사실 보고값이 2개 이상이면 그것을, 아니면 각 크레아티닌에서 현재 나이로 계산한 값을 쓴다(나이 차이에 따른 오차는 1년에 1% 안팎) |
| 확인 필요 | Bridge 공유: 200 고정 안내, 몇 글자 조각 `delta`, DUR만 묻는 질문은 블록 뒤 해설로 끝남(P-R11) |
| 확인 필요 | `capable` 프로필의 OpenAI 경로 품질(OpenAI 키 사용 불가로 미측정, P-R12) |
| 확인 필요 | 문장 검증의 오탐·미탐률. 179개 답변으로 보정했고 생략 안내 비율을 게이트 `warn`으로 추적 |
| 확인 필요 | OpenAI 계정의 데이터 보관 조건(ZDR 계약 여부). 요청에는 `store=false`를 넣는다 |
| 확인 필요 | 일반 사용자 설명에 출처 없는 일반 의학 지식을 허용할지(현재 `AX_G_ATTRIBUTED_SOURCES_ONLY` 정책을 따름) |
| 확인 필요 | 약가마스터 `제품코드(개정후)`와 처방전·DUR 9자리 코드의 일치율(실제 파일로 확인). e약은요 문장은 "임의 가공 금지"에 맞춰 태그 제거 외에 고치지 않는다 |
| 확인 필요 | `consumer` 답변·OCR 평가셋과 합격 기준(5절) |
| 사실 | 음성 입력은 설정으로 켜고 끄는 선택 기능이고, STT는 OpenAI API를 쓰되 로컬 Whisper로 교체할 수 있어야 한다(사용자 요청 2026-12-02) |
| 가정 | Bridge(의료진 화면)가 녹음·전사문 표시·수정과 확인 뒤 기존 채팅·추천 API 호출을 맡는다. 이 API는 전사문을 질문으로 자동 전달하지 않는다 |
| 가정 | 로컬 Whisper는 OpenAI 전사 API(`/v1/audio/transcriptions`) 형식을 제공하는 서버(vLLM 등)로 띄운다. 서버 버전별 지원 음성 형식(특히 브라우저 `webm`/opus)이 GPU 서버에서 그대로 전사되는지 **확인 필요**(안 되면 Bridge 녹음 형식을 `wav`·`ogg`로 바꾸거나 ffmpeg가 있는 서버를 쓰고, 그래도 안 되면 R-F45 재개) |
| 가정 | 음성 요청 최대 크기 기본 10MB(의사 질의는 수십 초 단위), 상한 25MB(OpenAI 전사 API 업로드 상한) |
| 사실 | 음성 인식 경로만 이 API가 전사문을 비식별화한다(R-F46). 키보드 질문은 지금처럼 Bridge가 관리한다(사용자 결정 2026-12-03). 규칙 기반이라 문맥 없이 말한 이름("철수가 열이 나요")은 가리지 못하며, 의사 확인 단계가 마지막 방어선이다 |
| 사실 | 로컬 Whisper는 별도 GPU 서버에서, OpenAI STT는 GPU 없는 API 서버에서 쓴다. 개발 PC에는 GPU가 없다(사용자 결정 2026-12-03) |
| 사실 | 로컬 Whisper용 전처리(R-F45)는 이 API에 넣지 않고 보류한다(사용자 결정 2026-12-03) |
| 확인 필요 | `consumer` 프로필(일반 사용자)에도 음성 입력을 열지 여부. 설계는 엔진 경계·서비스를 프로필과 무관하게 두어 라우트만 추가하면 되게 한다 |
| 확인 필요 | Bridge가 JSON base64 대신 multipart 업로드를 요구하는지. multipart는 새 패키지(`python-multipart`)가 필요하다 |
| 확인 필요 | 로컬 Whisper 서버 종류·모델(GPU 서버), STT 평가셋과 합격 기준(5절, P-R16) |
| 승인 필요 | 사고 길이 상한용 SGLang `--enable-custom-logit-processor`: 요청의 처리기를 역직렬화하므로 SGLang이 내부망에만 있고 호스트 포트가 없는 구성에서만 켠다(보안 검토, Two-way) |
| 승인 필요 | 출시 게이트 기준값(`benchmarks/gates.json`) 완화: 품질 책임자 승인, 변경 이력과 함께(Two-way) |
| 승인 필요 | 실제 PHI를 외부 Provider로 보내기 전 개인정보·보안 승인(기관 개인정보·보안 담당, One-way) |
| 승인 필요 | 운영 전환 시 API 인증·감사 저장소·Redis TLS([current_architecture.md](current_architecture.md) 마지막 절) |
| 승인 필요 | `consumer` API 공개 방식(호스트 포트·인증 헤더·TLS)과 DB 읽기 전용 계정 분리(Two-way) |
| 사실 | 의사 음성의 OpenAI 전송(`AX_G_STT_PROVIDER=openai`)은 설정으로 켜고 끄는 선택 기능이므로 구현을 먼저 한다(사용자 결정 2026-12-03). 켜면 비식별화 전 원본 음성(환자 이름 발화 가능)이 외부로 나가며 보낸 음성은 되돌릴 수 없다(One-way). 운영에서 켜는 시점은 운영자가 정하고, 끄기는 `none`(Two-way) |
| 승인 필요 | OpenAI 전사 API 비용(분 단위 과금)과 로컬 Whisper GPU 자원 |

## 7. 추적성

| R-ID | 설계 결정 | 구현 Step | 검증 |
|---|---|---|---|
| R-F01 | D-01, D-03, D-04, D-06 | P-03, P-04, P-06, P-11, P-20 | `tests/test_api.py` |
| R-F02 | D-03, D-04 | P-03, P-04 | `tests/test_api.py`, `tests/adapters/test_main_bridge.py` |
| R-F03 | D-03 | P-03 | `tests/adapters/test_main_bridge.py` |
| R-F04 | D-04 | P-04 | `tests/adapters/test_redis_context_store.py` |
| R-F05 | D-01, D-06, D-07 | P-06, P-10, P-11 | `tests/test_api.py`, `tests/services/test_clinical_chat.py` |
| R-F06 | D-01, D-06 | P-06, P-11 | `tests/test_emr_summary.py` |
| R-F07 | D-08 | P-07 | `tests/services/test_clinical_evidence.py` |
| R-F08 | D-08, D-13 | P-07, P-12 | `tests/corpus_store/test_postgres_store.py` |
| R-F09 | D-02, D-08 | P-02, P-07 | `tests/test_config.py` |
| R-F10 | D-07, D-10 | P-08, P-10 | `tests/services/test_clinical_recommendation.py` |
| R-F11 | D-01, D-10 | P-08, P-11 | `tests/test_clinical_recommendation_api.py` |
| R-F12 | D-11 | P-08 | `tests/services/test_clinical_dosing.py` |
| R-F13 | D-12 | P-09, P-R03, P-R04 | `tests/services/test_dur_check.py` |
| R-F14 | D-12, D-15 | P-09, P-R02 | `tests/services/test_dur_check.py` |
| R-F15 | D-07 | P-10 | `tests/services/test_question_facts.py` |
| R-F16 | D-16 | P-05 | `tests/services/test_clinical_calculations.py` |
| R-F17 | D-10 | P-08, P-R07, P-R06 | `tests/services/test_emr_mapping.py` |
| R-F18 | D-09, D-13 | P-12, P-13 | `tests/corpus_store/test_live_corpus.py` |
| R-F19 | D-13 | P-12 | `tests/test_migrations.py` |
| R-F20 | D-14 | P-14 | `tests/test_reference_data.py` |
| R-F21 | D-05 | P-02, P-06 | `tests/adapters/test_openai.py` |
| R-F22 | D-01 | P-11 | `tests/test_api.py` |
| R-F23 | D-05, D-18, D-19 | P-19, P-R12 | `tests/test_config.py`, `tests/adapters/test_openai.py` |
| R-F24 | D-19 | P-16 | `tests/test_prompt_data_labels.py` |
| R-F25 | D-07, D-20 | P-17, P-19 | `tests/services/test_answer_review.py` |
| R-F26 | D-06 | P-18 | `tests/services/test_answer_review.py` |
| R-F27 | D-06, D-21 | P-21, P-24 | `tests/services/test_answer_verification.py` |
| R-F28 | D-07 | P-17 | `tests/test_clinical_recommendation_api.py` |
| R-F29 | D-06, D-23 | P-23 | `tests/services/test_answer_review.py` |
| R-F30 | D-02, D-10 | P-26, P-R14 | `tests/test_config.py` |
| R-F31 | D-05 | P-29 | `tests/adapters/test_openai.py` |
| R-F32 | D-05, D-18 | P-30, P-R14 | `tests/adapters/test_openai.py`, `tests/test_config.py` |
| R-F33 | D-02, D-26 | P-35, P-38 | `tests/test_consumer_api.py`, `tests/test_config.py`, `tests/test_runtime.py` |
| R-F34 | D-27, D-28, D-32 | P-36, P-38 | `tests/test_consumer_api.py`, `tests/services/test_consumer_health.py` |
| R-F35 | D-27, D-29, D-30 | P-37, P-38 | `tests/test_consumer_api.py`, `tests/services/test_prescription.py` |
| R-F36 | D-29 | P-37 | `tests/services/test_prescription.py` |
| R-F37 | D-02, D-30 | P-34, P-38, P-41, P-R15 | `tests/adapters/test_ncp_ocr.py`, `tests/adapters/test_openai_ocr.py`, `tests/test_config.py` |
| R-F38 | D-33 | P-42, P-43, P-R15 | `tests/drug_info_store/` |
| R-F39 | D-29, D-34 | P-44, P-R15 | `tests/services/test_drug_info.py`, `tests/services/test_prescription.py` |
| R-F40 | D-35 | P-45 | `tests/services/test_prescription.py`, `tests/test_consumer_api.py` |
| R-F41 | D-02, D-36, D-41 | P-47, P-48, P-51, P-R16 | `tests/test_config.py`, `tests/adapters/test_openai_stt.py`, `tests/test_transcription_api.py` |
| R-F42 | D-37 | P-47, P-50 | `tests/test_transcription_api.py` |
| R-F43 | D-38 | P-49, P-50 | `tests/services/test_speech.py` |
| R-F44 | D-36, D-39 | P-48, P-49, P-R16 | `tests/test_config.py`, `tests/adapters/test_openai_stt.py` |
| R-F45 | D-40 | P-52(보류) | 보류 |
| R-F46 | D-42 | P-49, P-50 | `tests/services/test_speech.py`, `tests/test_transcription_api.py` |
| R-N01 | D-01, D-05 | P-06, P-11 | `tests/test_api.py` |
| R-N02 | D-01 | P-11 | `tests/test_api.py` |
| R-N03 | D-02 | P-02 | `tests/test_config.py`, `tests/test_runtime.py` |
| R-N04 | D-02, D-04 | P-02, P-04 | `tests/test_runtime.py` |
| R-N05 | D-17 | P-01, P-R01 | `tests/test_architecture.py` |
| R-N06 | D-07, D-10, D-11, D-12, D-29 | P-08, P-09, P-10, P-37 | 서비스 단위 테스트 |
| R-N07 | D-08, D-18 | P-15 | compose 구성 검토 |
| R-N08 | D-18 | P-15, P-27 | 배포 문서 절차, `docker compose … config` |
| R-N09 | D-08, D-10 | P-07, P-08 | `tests/services/test_assessment_schema.py` |
| R-N10 | D-01, D-05 | P-20, P-28 | `tests/test_api.py`, `tests/adapters/test_openai.py` |
| R-N11 | D-06, D-21 | P-21, P-22 | `tests/services/test_answer_verification.py` |
| R-N12 | D-22 | P-22, P-R10 | `tests/benchmark/test_gate.py`, 서버 `gate.json` |
| R-N13 | D-05 | P-25 | `tests/adapters/test_openai.py` |
| R-N14 | D-01, D-02, D-24 | P-31, P-R11 | `tests/test_api.py`, `tests/test_config.py` |
| R-N15 | D-18, D-25 | P-32 | 수동: 훅 설치 후 커밋 → `dist/bundles/` |
| R-N16 | D-31 | P-39 | `tests/test_compose_consumer.py` |
| R-N17 | D-27, D-28, D-29 | P-36, P-37, P-38 | `tests/test_consumer_api.py`, `tests/services/test_consumer_health.py` |
| R-N18 | D-26, D-32 | P-33, P-35 | `tests/test_architecture.py`, 전체 회귀 |
| R-N19 | D-36, D-37, D-41 | P-47, P-48, P-50, P-51 | `tests/adapters/test_openai_stt.py`, `tests/test_transcription_api.py`, `tests/test_config.py` |
| R-N20 | D-17, D-37 | P-50, P-53 | `tests/test_architecture.py`, 전체 회귀 |
