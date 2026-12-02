# Bridge ↔ AX-G AI API 명세

내부 서버 간 API. 요청은 UTF-8 JSON이고, 답변을 만드는 엔드포인트는 모두 SSE(`text/event-stream`)로 응답한다(답변을 JSON으로 주는 엔드포인트는 없다. 소견 목록과 음성 전사만 JSON이다). 오류는 JSON이다. Bridge에서 인증·인가 및 EMR 조회를 수행한다. AI 서비스는 Bridge와 공유하는 내부 네트워크에 배치한다. 현재 AI API 자체에는 인증·인가 미들웨어가 없으므로 네트워크 접근 제어는 배포 측에서 담당한다. 생성 응답은 한국어를 목표로 하며 모델 출력에 따라 달라질 수 있다.

선택적 요청 헤더 `X-Request-ID`는 모든 응답 헤더에 반환된다. 생략하면 서버가 생성한다.

| 메서드 | 경로 | 용도 |
|---|---|---|
| GET | `/health` | 상태 확인 |
| GET | `/ready` | 준비 상태 확인(AI 설정·문맥 저장소·말뭉치) |
| POST | `/internal/v1/patient-context/stream` | EMR 준비 및 최초 요약 |
| POST | `/internal/v1/clinical-chat/stream` | 준비된 EMR로 채팅 답변 |
| POST | `/internal/v1/emr-summary/stream` | EMR을 한 번 요약(문맥 저장 없음) |
| POST | `/internal/v1/clinical-recommendations/stream` | 준비된 EMR로 의심 진단·추천 검사·협진 의견(말뭉치 규칙 + 근거) |
| GET | `/internal/v1/clinical-recommendations/findings` | `findings` 입력에 쓸 수 있는 소견·사건 키 목록 |
| POST | `/internal/v1/transcriptions` | 의사 음성 질의를 비식별화한 전사문으로 변환(선택 기능, JSON) |

`/stream`이 없는 같은 이름의 JSON 엔드포인트(`/internal/v1/patient-context` 등)는 제거했다(404).

## SSE 응답 형식 (모든 `/stream` 공통)

`Accept: text/event-stream`을 사용한다. 성공 시 `Content-Type: text/event-stream`으로 다음 이벤트를 보낸다.

```text
event: meta
data: {"source":"EMR 데이터베이스","emr_updated_at":"2026-09-22T10:30:00+09:00"}

event: delta
data: {"text":"최근 혈당을 "}

event: delta
data: {"text":"확인하세요."}

event: done
data: {}
```

- `meta`는 첫 이벤트이며 엔드포인트별 필드(아래 각 절)를 담는다. 값이 없는 필드는 생략한다.
- `delta.text`를 수신 순서대로 이어 붙인 것이 답변이다. 정상 완료는 `done`으로 표시한다.
- `delta`는 몇 글자(기본 4자 안팎) 조각으로 짧은 간격(기본 25ms)을 두고 온다. 서버가 검증을 통과한 문장을 화면용으로 나눠 보내는 것이므로, 받은 대로 바로 화면에 이어 붙이면 글자가 이어서 나온다(클라이언트에서 따로 속도를 조절할 필요 없음). 조각 경계는 단어·문장 경계와 무관하다.
- 첫 텍스트 전 오류는 아래 「오류」의 JSON 오류를 반환한다(HTTP 상태도 그 표대로).
- 전송 시작 후 실패하면 HTTP 200 상태에서 `error` 이벤트(`code`, `message`)를 보내고 `done`은 보내지 않는다. 부분 답변을 완료된 답변으로 취급하지 않는다.

AI 답변 점검(모든 `/stream` 공통): 답변 앞에 질문을 그대로 되풀이하면 그 부분을 빼고 보낸다. 질문 되풀이뿐이거나 내부 JSON을 출력한 답변은 첫 텍스트를 보내기 전에 AI에 한 번 다시 요청한다(그만큼 첫 글자가 늦어질 수 있다). 다시 받은 답변도 쓸 수 없으면 오류 대신 200으로 고정 안내 문장을 보낸다: DUR 점검 블록이 붙는 답변이면 "AI 답변 본문을 만들지 못했습니다. 처방 점검 결과는 아래와 같습니다." 뒤에 그 블록을, 아니면 "AI 답변을 만들지 못했습니다. 질문을 조금 바꾸거나 다시 시도해 주세요."를 보낸다(서버 로그 `provider_answer_fallback`으로 집계). AI 호출 자체의 실패(연결·시간 초과 등)는 그대로 `AI_PROVIDER_UNAVAILABLE`이다.

문장 검증(모든 `/stream` 공통): 서버는 답변을 문장(줄·문장 끝) 단위로 내보내며, 문장마다 이 요청의 자료(EMR·규칙 평가·근거·질문)와 코드로 대조한다. 자료에 없는 날짜, 자료에 없는 환자 수치(임상 단위가 붙은 값; 기준값·계산한 차이는 제외), 측정 시점 없는 혈당에 붙인 공복·식후, 처방일 없는 처방에 붙인 날짜, 처방 중단·변경 명령형 지시가 대상이다. 첫 문장을 보내기 전에 걸리면 AI에 한 번 다시 요청하고, 보내기 시작한 뒤(또는 다시 받은 답변에서) 걸린 문장은 빼고 답변 끝(DUR 점검 블록 앞)에 "(일부 내용은 EMR과 대조되지 않아 생략했습니다.)"를 붙인다. 통과한 문장이 없으면 위의 고정 안내 문장을 보낸다. 그래서 첫 글자는 첫 문장이 완성·검증된 뒤 나오며, 검증을 통과한 문장만 위의 작은 조각으로 나뉘어 나간다(검증 전 토큰은 보내지 않는다). 임상 판단의 적절성과 누락은 검증 대상이 아니다.

## EMR 입력과 환자 문맥

Bridge가 EMR을 조회해 `emr_payload`로 전달한다. `patient_id`는 빈 문자열일 수 없으며, 원문 `patient.patientId`와 일치해야 한다. 원문 객체 또는 `{"data": 원문객체}` 형식을 받는다.

기존 주요 목록과 진단·계산 입력을 변환하고, 추가 임상 필드도 식별자 제거 후 반영한다. 따라서 실제 요약 내용은 전달된 데이터와 변환 가능한 필드에 따라 달라진다. `emr_updated_at`은 변환된 측정·검사 기록에서 확인된 가장 최근 시각이며, 해당 시각이 없으면 준비 시각이다. EMR 전체의 최종 수정 시각을 보장하지 않는다.

채팅과 추천 API는 먼저 `patient-context/stream`을 호출해야 한다. 준비된 비식별 문맥은 환자별로 저장하며 대화 이력은 저장하지 않는다.

- 기본 저장소는 프로세스 메모리다. 재시작하면 사라지고 다른 워커·인스턴스와 공유되지 않는다. 기본 보관 기간은 12시간(`AX_G_PATIENT_CONTEXT_TTL_SECONDS`), 최대 1,000개(`AX_G_PATIENT_CONTEXT_MAX_ENTRIES`)이며 만료되거나 용량 제한으로 제거되면 다시 준비해야 한다.
- `AX_G_PATIENT_CONTEXT_REDIS_URL`을 설정하고 기동 시 Redis에 연결되면 워커·인스턴스 간 문맥을 공유한다. Redis 키에는 환자 ID의 SHA-256 해시를 사용하고 값에는 비식별 문맥과 규칙 입력용 필드가 저장된다. 보관 기간은 같은 TTL 설정을 사용하며 Redis의 메모리 정책에 따라 조기 제거될 수 있다. 기동 시 연결 실패하면 프로세스 메모리로 대체한다. 기동 후 Redis 작업 실패는 `EMR_UNAVAILABLE`이다.
- 유효한 준비 요청의 처리가 시작되면 동일 환자의 기존 문맥을 먼저 삭제한다. 이후 EMR 검증이나 요약 생성에 실패해도 기존 문맥은 복구되지 않는다. 요청 형식 검증 또는 서비스 의존성 확인 단계에서 거부된 경우에는 삭제 단계에 도달하지 않을 수 있다. 같은 환자의 준비 요청은 Bridge에서 직렬화하는 것이 안전하다.

## 환자 EMR 준비

`POST /internal/v1/patient-context/stream`

요청:

```json
{
  "patient_id": "pid-4356",
  "emr_payload": {
    "patient": {"patientId": "pid-4356"},
    "bloodPressureList": [],
    "bloodSugarList": [],
    "oxygenSaturationList": [],
    "labResultList": [],
    "medicineDtailList": []
  }
}
```

응답(SSE):

```text
event: meta
data: {"patient_id":"pid-4356","status":"ready","source":"EMR 데이터베이스","emr_updated_at":"2026-09-22T10:30:00+09:00"}

event: delta
data: {"text":"최근 혈당은 "}

event: done
data: {}
```

- `meta`: `patient_id`, `status`(`ready`), `source`, `emr_updated_at`.
- 요약은 텍스트이며, 한 줄 요약 다음에 추가 요약 4~5줄을 요청한다. 기록이 부족하면 줄 수가 줄어들 수 있다. EMR에 기록된 사실을 요약하고 새로운 추정 진단은 제외하도록 요청한다. 출력은 모델에 따라 달라진다.
- 요약은 서버가 EMR에서 만든 기록 블록으로 끝난다(마지막 `delta`): `[기록 — 진단·처방]` 아래 `• 진단: 이름(코드), …`, `• 처방: 약품명 1회 용량 1일 n회(처방일 YYYY-MM-DD 또는 처방일 기록 없음); …`. 빈 목록으로 온 항목은 `기록 없음`, 전달되지 않은 항목은 줄을 쓰지 않는다. 독립 EMR 요약(`/emr-summary/stream`)도 같다.
- 채팅용 문맥은 `meta` 전송 시점에 이미 준비되어 있으므로, 요약 스트리밍 중에도 채팅을 요청할 수 있다.
- EMR 검증 실패(`PATIENT_MISMATCH`, `EMR_UNAVAILABLE`)와 첫 텍스트 전 AI 실패(`AI_PROVIDER_UNAVAILABLE`)는 JSON 오류로 반환하며 문맥을 준비하지 않는다.
- 전송 시작 후 실패하면 `error` 이벤트를 보내고 준비된 문맥을 삭제한다. 이후 채팅은 `PATIENT_CONTEXT_NOT_READY`가 되므로 다시 준비해야 한다.

## 채팅

`POST /internal/v1/clinical-chat/stream`

요청:

```json
{
  "patient_id": "pid-4356",
  "question": "최근 혈당을 요약해 주세요.",
  "reference_record": "추가 참고 기록"
}
```

`patient_id`와 `question`은 필수이며 공백만 입력할 수 없다. `reference_record`는 선택 사항이고 제공할 경우 공백만 입력할 수 없으며 최대 12,000자다. 허용되지 않은 최상위 필드는 오류다. `question`과 `reference_record`는 EMR 매퍼의 식별자 제거를 거치지 않고 Provider에 전달되므로 Bridge에서 내용을 관리한다.

응답(SSE): 위 「SSE 응답 형식」과 같다. `meta`는 `source`, `emr_updated_at`과 근거 인용이 있을 때 `evidence`다.

### `meta.evidence` (최신화 근거 인용)

AI 서버에 근거 검색이 구성되어 있고 질문에 맞는 근거가 있을 때만 들어간다. 기록된 값만 묻는 질문(예: "최근 혈압 기록 알려줘", "크레아티닌 이전 값과 비교")은 일반 근거를 검색하지 않는다. 기준·목표·의미·치료를 함께 묻거나 진단·검사·약물 점검 질문이면 검색한다. PostgreSQL 말뭉치 또는 `AX_G_EVIDENCE_CORPUS_DIR`의 파일을 사용한다. 없으면 필드 자체가 생략된다. 답변 본문의 `[근거 n: 출처명]`(다시 인용하면 `[근거 n]`) 번호가 `n`과 같다. 검수 상태는 `review_status` 데이터로 제공되며 `review_label`은 반환하지 않는다. 출처 제목·링크는 이 목록에서 확인한다.

```json
"evidence": [
  {
    "n": 1,
    "chunk_id": "369-C03-chunk",
    "claim_id": "369-C03",
    "title": "담낭 및 담도질환 > 급성 담낭염 수술 시기와 수술 불가 환자",
    "text": "급성 담낭염 수술 시기와 수술 불가 환자\n복강경 담낭절제가 1차 치료이고 …",
    "review_status": "draft",
    "region": "EU", "region_label": "유럽", "priority": "primary",
    "sources": [{"id": "PAPER-WSES-CHOLECYSTITIS-2020", "title": "…", "citation": "Pisano M et al. World journal of emergency surgery : WJES 2020. doi:…", "locator": "Statements 3.1–3.5; 4.1–4.2; 6.1–6.9", "url": "https://…", "license": "CC BY"}],
    "conflicts": ["조기 수술 시점: 원문 진단 후 48–72시간 vs WSES 입원 7일·증상 10일 이내 가능한 빨리."],
    "updated_at": "2026-11-10"
  }
]
```

- 경고 문구는 응답에 넣지 않는다(`review_label`·`review_notice`·`notice`·`dose_notice`·`unreviewed` 없음). 서비스 자체가 의료진 참고용이므로 화면에 미검수·참고용 경고를 반복하지 않고, 각 내용은 출처(`sources`)로 근거를 밝힌다. `review_status`(`draft`/`approved`)는 데이터로만 남는다. 미검수(`draft`) 근거를 쓸지는 `AX_G_EVIDENCE_INCLUDE_UNREVIEWED`로 정한다(코드 기본 false, 제공된 Compose 설정은 true).
- `text`는 지침·허가사항의 일반 근거이며 환자 기록이 아니다. 근거 문단의 용량 수치를 이 환자 용량으로 쓰지 않는다(환자 값에 적용한 용량은 `dose_assessments`).
- 출처 표시: 화면에는 `sources[]`의 `title`(있으면 `citation`), `url`, `license`를 함께 보여준다. CC BY 출처는 저자·제목·라이선스 표시가 이용 조건이다. `license`는 `CC0 1.0`, `CC BY`(버전이 확인되면 `CC BY 4.0` 등), `Public domain (U.S. Government work)`, `Copyright-free (U.S. Government work)` 중 하나다.
- 출처 우선순위: **국내 > 미국 > 유럽 > 그 밖**. 각 근거에 `region`(`KR`·`US`·`EU`·`INTL`)과 `region_label`(국내·미국·유럽·국제·기타)이 있고 `sources[]`도 국내 출처부터 정렬한다. 말뭉치에 국내 기준의 대체 관계가 명시된 경우 국외 근거는 `priority: "reference"`와 `superseded_by`(대체한 국내 주장 ID)가 붙고 목록 뒤로 간다 — 화면에서는 "참고(국외 기준)"로 표시한다. 국내 기준이 없는 주제의 국외 근거는 `priority: "primary"`.
- 출처 표시 가능 자료만 사용(`AX_G_ATTRIBUTED_SOURCES_ONLY`, 기본 true): 라이선스·제목이 없는 출처의 근거·규칙은 인용하지 않는다. 같은 형식의 `sources`가 추천 응답의 `assessment.items[].sources`에도 들어간다.

## 독립 EMR 요약

`POST /internal/v1/emr-summary/stream`은 환자 EMR 준비와 같은 요청 본문을 받아 한 번 요약한다. 사전 준비가 필요 없고 채팅용 문맥을 저장하거나 변경하지 않는다. `meta`는 `source`, `emr_updated_at`이며 근거를 인용하지 않는다. 이벤트 형식과 오류 처리는 위 「SSE 응답 형식」과 같다.

## 추천 진단·검사

`POST /internal/v1/clinical-recommendations/stream`은 `patient-context/stream`으로 준비된 환자에 대해 최신화 말뭉치의 진단·검사·협진·추적 규칙을 EMR 사실에 적용하고, 그 결과와 근거 문단으로 의심 진단·추천 검사(혈액·소변, 영상, 내시경, 조직, 기능 검사)·협진 의견을 만든다. `AX_G_CLINICAL_DOSES_ENABLED=true`이면 용량 규칙(3단계)도 적용해 `assessment.dose_assessments`를 함께 반환한다(아래 「약물 용량 참고」).

요청:

```json
{
  "patient_id": "pid-4356",
  "clinical_note": "2달 전부터 복통과 배변습관 변화, 혈변, 체중 4kg 감소",
  "findings": {"hematochezia": true, "prior_hbv_triple_panel": false},
  "question": "대장 쪽 검사가 필요한지 정리해줘",
  "dose_drugs": ["레보티록신"]
}
```

- `patient_id`는 필수이며 공백만 입력할 수 없다. 나머지 네 필드는 선택이다. `patient_id`만 보내면 EMR 사실만으로 평가한다. 허용되지 않은 최상위 필드는 오류다.
- `question`은 제공 시 공백만 입력할 수 없고 최대 2,000자다. `clinical_note`와 마찬가지로 EMR 매퍼의 식별자 제거를 거치지 않고 Provider에 전달된다.
- `findings`는 최대 200개이며, `dose_drugs`의 각 값은 공백을 제외하고 1~100자다.
- `dose_drugs`(최대 20개, 3단계 사용 시): 용량을 계산할 약. 성분 ID(`levothyroxine`)·약효군 ID(`basal_insulin`)·한글/영문 성분명(`레보티록신`)을 받는다. 현재 처방 약은 넣지 않아도 자동 포함된다. 용량 규칙이 있는 약 목록은 `GET /internal/v1/clinical-recommendations/findings`의 `dose_drugs`.
- `clinical_note`(최대 4,000자): 의료진이 입력한 증상·소견. AI가 소견 키로 추출해 규칙에 반영하고(`assessment.findings_used`로 반환), 추천 문장 생성에도 쓴다. **식별정보를 넣지 않는다** — 매퍼를 거치지 않고 Provider로 전달된다.
- `findings`: 소견 키 → `true`(있음)/`false`(없음). 메모 추출 결과보다 우선한다. 목록에 없는 키는 무시하고 `assessment.unknown_findings`로 돌려준다. 키 목록은 `GET /internal/v1/clinical-recommendations/findings`.

응답(SSE): `meta`에 `source`, `emr_updated_at`, 규칙 평가 결과 `assessment`와 근거가 있을 때 `evidence`가 먼저 오고, 이후 `delta`/`done`은 「SSE 응답 형식」과 같다. 소견 추출과 규칙 평가는 첫 이벤트 전에 끝난다. 아래는 `meta`와 이어 붙인 답변(`answer`)을 한 객체로 보인 예시다.

```json
{
  "answer": "67세 남성 2형 당뇨 환자로, 혈변·체중 감소를 동반한 배변습관 변화가 있어 대장 병변 평가가 우선입니다.\n의심 진단\n• …\n추천 검사\n• 대장 출혈·종양 의심 → 대장내시경(내시경검사): … [근거 1: 일본소화기병학회 IBS 지침 2020]\n…",
  "source": "EMR 데이터베이스",
  "emr_updated_at": "2026-09-04T09:00:00+09:00",
  "assessment": {
    "items": [
      {
        "record_id": "352-C01-K2", "claim_id": "352-C01", "kind": "referral", "status": "met",
        "topic": "진단 기준과 경고 증상에 따른 대장내시경", "chapter": "352",
        "referral_to": "소화기내과(대장내시경)",
        "matched": ["finding:chronic_abdominal_pain_with_bowel_change", "finding:hematochezia"],
        "missing": [],
        "review_status": "draft",
        "sources": [{"id": "PAPER-JSGE-IBS-2020", "title": "…", "locator": "…", "url": "https://…"}],
        "evidence_refs": [1]
      },
      {
        "record_id": "335-C03-K1", "kind": "workup", "status": "met", "topic": "CKD 검사 대상과 검사 항목",
        "tests": [{"id": "UACR", "name": "소변 알부민/크레아티닌 비", "category": "검체검사(혈액·소변 등)", "reason": "알부민뇨"}],
        "matched": ["나이 > 60 (환자 값 67)", "진단 기록 E11 (E11.9)"], "strength": "VA/DoD Rec 1 (Weak for)",
        "review_status": "draft", "sources": ["…"], "evidence_refs": [2]
      }
    ],
    "lab_interpretations": [
      {"lab": "Na", "name": "나트륨", "value": 131.0, "unit": "mmol/L", "band": "경도", "context": "저나트륨혈증 생화학적 중증도", "review_status": "draft", "evidence_refs": [3]}
    ],
    "findings_used": {"chronic_abdominal_pain_with_bowel_change": true, "hematochezia": true},
    "unknown_findings": [],
    "mapping_issues": [{"kind": "lab_unmapped", "code": "HbA1c", "name": "당화혈색소", "detail": "사이트 매핑에 없는 검사 코드", "suggestion": "HbA1c"}]
  },
  "evidence": [{"n": 1, "chunk_id": "352-C01-chunk", "review_status": "draft", "sources": ["…"], "…": "채팅 evidence와 같은 형식"}]
}
```

`meta.assessment.medication_alerts`(DUR 사용 시): 현재 처방(`medicineDtailList[].medCode` = 9자리 보험 제품코드)을 심평원 DUR 의약품 목록(PostgreSQL `dur` 스키마의 활성 데이터셋)과 대조한 결과. DB나 활성 데이터셋이 없으면 필드를 생략한다.

```json
"medication_alerts": {
  "alerts": [
    {"type": "병용금기", "status": "met", "products": [{"med_code": "111111111", "med_name": "클래리정", "ingredient_name": "clarithromycin"}, {"med_code": "222222222", "med_name": "심바정", "ingredient_name": "simvastatin"}],
     "detail": "근육병증의 위험 증가 가능", "notice": {"no": "2020", "date": "2020-01-01"}},
    {"type": "임부금기", "status": "possible", "grade": "1등급", "missing": [{"key": "pregnancy", "label": "임신 여부(가임기 여성)"}], "…": "…"}
  ],
  "unmapped": [{"med_code": "999999999", "med_name": "…", "detail": "DUR 목록에 없는 제품코드 — DUR 점검 제외"}],
  "source": {"id": "KR-HIRA-DUR-2026-06", "title": "건강보험심사평가원 의약품안전사용서비스(DUR) 의약품 목록(2026.6) — 공공데이터포털", "license": "KOGL Type 1 (공공누리 제1유형 — 출처표시)", "region": "KR", "url": "https://www.data.go.kr/data/15127983/fileData.do"}
}
```

- `type`: `병용금기`(현재 처방 두 약의 성분 조합), `연령금기`(나이 조건 충족, 나이 모르면 판정 안 함), `임부금기`(임신 소견 입력 시 `met`, 임신 여부를 모르는 15–49세 여성과 메모·질문의 임신 여부가 서로 다른 경우는 `possible`), `노인주의`(65세 이상 — 기준 나이는 공고 원문 대조 필요).
- `condition_note`: 목록의 비고(예: "48시간 이내 병용금기", "1주에 MTX 15mg 이상 투여시 병용금기")를 그대로 보여준다 — 비고의 용량 조건은 평가하지 않는다. DUR 용량주의·투여기간주의 목록은 아직 원본 파일이 없어 쓰지 않는다.
- 화면에는 출처(`source.title`, 공공누리 제1유형)를 함께 표시한다. 답변에서는 아래 고정 블록 제목(`[처방 점검 — 심평원 DUR 목록]`)으로 출처를 밝힌다. 처방 변경을 지시하지 않는다.
- 채팅에서도 질문에 `병용`, `금기`, `상호작용`, `DUR`, `처방`, `복용`, `약`, `같이 먹어도`, `임신` 등이 있거나 약 이름이 있으면 같은 점검 결과를 답변에 반영한다. 그 밖의 질문(SOAP·요약 등)에도 현재 처방에 DUR 경고가 있으면 경고만 AI 입력에 넣는다(임신 여부는 모름으로 점검).
- DUR 판정은 서버가 만든 고정 블록으로만 표시한다. AI는 본문에서 DUR 경고를 다시 나열하거나 병용 가능 여부를 판단하지 않는다(작은 자체 모델이 경고를 약하게 쓰거나 뒤집는 사례가 있었다). 채팅·추천 답변은 DUR 점검 결과가 있으면 이 블록으로 끝난다(`done` 직전의 마지막 `delta`).
  - 경고마다 한 줄: `• 유형(등급·조건): 제품 + 제품 — 사유 (비고: …)`. 질문에서 추가하려는 약은 제품 뒤에 `(추가 시)`.
  - 경고가 없으면 `• 현재 처방: DUR 목록상 해당 경고 없음`(EMR에 처방이 없으면 이 줄은 쓰지 않는다).
  - 경고가 없는 추가 예정 약: `• 추가 예정 약 이름: 현재 DUR 목록상 해당 경고 없음`.
  - DUR 목록에 없는 제품코드: `• DUR 점검 제외(목록에 없는 제품코드): 약품명`.
  - 질문이 DUR 점검만 물으면(`DUR`·`병용`·`금기`·`상호작용`·`같이/함께 먹어도·써도` 등이 있고 이유·대안·용량·요약·검사·임신 등 다른 내용은 묻지 않는 질문) 서버가 먼저 답한다: 본문은 "처방 점검 결과는 아래와 같습니다." 한 문장이고 그 뒤에 이 블록이 붙는다(첫 `delta` 하나). 이때 `meta`에 근거 문단(`evidence`)은 없다. 자체 모델용 `compact` 프로필은 여기서 끝난다. DUR 점검 결과가 없으면(예: 처방 없음) AI가 답한다.
  - (고성능 모델용 `capable` 프로필) 위 블록은 같고, 본문에서 질문과 관련 있는 경고의 임상적 의미(예상 위험, 확인할 증상·검사)를 DUR 사유·근거 문단 범위에서 설명할 수 있다. DUR만 묻는 질문은 위와 같이 서버가 블록을 먼저 보내고(첫 글자가 바로 나온다), 그 뒤에 `[처방 점검 해설]` 제목으로 AI의 짧은 해설(다섯 문장 이내)을 잇는다 — 이 경우 답변은 블록이 아니라 해설로 끝난다. 해설 생성이 실패하면 블록만으로 정상 종료한다(`done`). 경고를 새로 만들거나 약하게 쓰거나 '안전하다'로 바꾸지 않으며 처방 변경을 지시하지 않는 것은 같다. 처방 중단·대체·용량 변경은 '검토할 수 있다'는 선택지로만 쓰고, 선택지마다 근거(`(근거: 처방 점검 — 유형, 사유)` 또는 `[근거 n: 출처명]`)를 붙인다. 근거를 댈 수 없는 선택지는 쓰지 않는다.

  ```text
  …AI 답변…

  [처방 점검 — 심평원 DUR 목록]
  • 병용금기: 클래리온정(클래리트로마이신) + 심바타틴정20밀리그램(심바스타틴) — 근병증, 횡문근융해의 위험증가
  • DUR 점검 제외(목록에 없는 제품코드): 레보티록신나트륨정 0.1mg
  ```
- 채팅에 싣는 규칙 결과는 질문에 따라 다르다. 진단·검사·협진 질문(또는 임신 밖의 소견을 말한 질문)에는 규칙 항목 전체를, 약·처방·임신·용량 질문에는 DUR·용량 결과만, 그 밖의 질문에는 DUR 경고만 싣는다.
- 질문(추천 API는 `question`·`clinical_note`)에서 읽는 사실(LLM 호출 없이 규칙으로 판정):
  - 임신 여부: "임신 12주", "임산부"처럼 명시하면 `met`, "임신 아님"이면 점검 제외. "임신 여부 확인"처럼 묻는 말은 판정하지 않는다. `findings_used.pregnancy`로 보이며, 명시 입력 `findings` > 메모 추출 > 질문 순으로 우선한다.
  - 질문에 상태 변화 표현("출산 후", "분만했어요", "유산 후", "임신 중절 후", "새로 임신 확인", "이번에 임신")이 있으면 메모보다 질문 값을 쓴다(EMR 메모 작성 뒤 바뀐 상태).
  - 그런 표현 없이 메모와 질문의 임신 여부가 다르면 어느 쪽도 적용하지 않는다: `findings_used`에서 빠지고 `assessment.finding_conflicts.pregnancy = {"clinical_note": true, "question": false}`로 돌려주며, 임부금기는 나이와 상관없이(남성 제외) `possible`(missing label "임신 여부(진료 메모와 질문이 서로 다름 — 확인 필요)")로 표시한다. 화면에서 확인받은 값을 `findings.pregnancy`로 다시 보내면 충돌 없이 그 값을 쓴다.
  - 추가하려는 약: 질문에 `추가`, `같이`, `복용`, `처방` 등과 함께 약 이름(한글 성분명 — 염 이름 생략 가능, 예: 와파린 — 또는 영문 성분명)이 있으면 그 성분의 모든 제형 코드로 현재 처방과 함께 점검한다. 해당 경고의 `products[].proposed`가 `true`이고, 인식한 약은 `medication_alerts.proposed`에 담긴다. 이미 처방된 성분은 처방으로만 점검한다.
  - 용량 규칙이 있는 약 이름은 채팅에서도 `dose_drugs`처럼 용량 평가에 포함한다.

### 소견·약물 목록 조회

`GET /internal/v1/clinical-recommendations/findings`는 현재 사용 가능한 규칙의 `findings` 키 배열, 규칙 수 `rules`, 미검수 규칙 수 `unreviewed_rules`, 용량 규칙의 약물 ID 배열 `dose_drugs`를 반환한다. 목록과 개수는 활성 말뭉치 및 설정에 따라 달라진다. 사용 가능한 추천 규칙이 없으면 `503 RECOMMENDATION_UNAVAILABLE`을 반환한다.

### 약물 용량 참고 (3단계, `AX_G_CLINICAL_DOSES_ENABLED=true`)

`assessment.dose_assessments`: 말뭉치 용량 규칙(`dose_rules`)을 현재 처방 약(성분 또는 약효군이 일치)과 `dose_drugs`에 적용한 결과. 3단계를 끄면 필드가 없고, 켰는데 해당 약이 없으면 빈 목록이다. 확인할 수 없는 `dose_drugs`는 `unmatched_dose_drugs`로 돌려준다.

```json
"dose_assessments": [
  {
    "record_id": "DR-PREGABALIN-DPN", "kind": "dose", "topic": "당뇨병성 말초신경병증 통증 약물",
    "drug": {"id": "pregabalin", "name": "프레가발린", "type": "ingredient"},
    "anchor": ["prescribed"], "indication": "당뇨병성 말초신경병증 통증",
    "prescriptions": [{
      "med_code": "…", "med_name": "리리카캡슐150밀리그램(프레가발린)", "dose": {"dosage": 150, "unit": "mg", "frequency": 2},
      "daily_mg": 300.0, "daily_basis": "1회 150 mg × 2회(frequency를 1일 횟수로 봄, interval 미기재)",
      "check": {"limit_daily_mg": 75.0, "limit_basis": "CrCl 15 이상 30 미만 mL/min 구간 1일 최대", "status": "exceeds"}
    }],
    "renal": {
      "param": "CrCl", "label": "크레아티닌 청소율(Cockcroft-Gault)", "value": 29.1, "unit": "mL/min",
      "test_date": "2026-09-04", "basis": "Cockcroft-Gault(실제 체중)",
      "band": {"range": "15 이상 30 미만 mL/min", "dose": [{"key": "daily_mg", "label": "1일 용량(mg)", "value": {"start": "25–50", "max": 75}}]}
    },
    "missing": [], "alert": "high",
    "alert_note": "미국 허가 기준 참고 범위 — 처방 용량으로 표시하지 않음",
    "review_status": "draft", "region": "US", "region_label": "미국", "priority": "primary",
    "sources": ["…"], "evidence_refs": [4]
  },
  {
    "record_id": "DR-LEVOTHYROXINE", "drug": {"id": "levothyroxine", "name": "레보티록신", "type": "ingredient"}, "anchor": ["requested"],
    "calculations": [{"name": "full_replacement_mcg_day", "formula": "weight_kg × 1.6", "unit": "mcg/day", "inputs": {"weight_kg": 58.0}, "value": 92.8}],
    "rules": [{"status": "met", "action": "1.6 mcg/kg/일보다 낮게 시작, 6–8주마다 조정", "alert": "caution", "matched": ["나이 >= 65 (환자 값 72)"]}],
    "reference": [{"key": "administration", "label": "투여 방법", "value": ["공복, 아침식사 30–60분 전", "…"]}],
    "…": "…"
  }
]
```

| 필드 | 의미 |
|---|---|
| `anchor` | `prescribed`(현재 처방 약), `requested`(`dose_drugs`로 요청) |
| `calculations` | 체중 등 이 환자 값(`inputs`)을 규칙 공식(`formula`)에 넣은 참고 계산값 `value` 또는 범위 `range`. 입력이 없으면 값 대신 `missing` |
| `renal` | 규칙이 쓰는 신기능 지표(`eGFR`·`CrCl`)의 환자 값·근거(`basis`: 검사실 보고값 또는 계산식)·검사일, 그 값이 속한 구간 `band`. CrCl을 eGFR로 대신하지 않는다. 이상체중 기준 규칙에 실제 체중 CrCl을 쓰면 `method_note` |
| `prescriptions[].daily_mg` | 처방 `dosage`×`frequency`(단위가 mg·g·mcg이고 `interval`이 없거나 1일일 때만). 주 단위·정·U 등은 계산하지 않음 |
| `prescriptions[].check` | 구간에 숫자 1일 최대가 있을 때 처방 1일 용량과 대조(`exceeds`/`within`) |
| `rules` | 용량 조건(시작 금지·감량·금기 등). `met` 충족, `possible`은 `missing` 확인 시 해당 |
| `reference` | 규칙의 표준·시작·최대 용량, 증량, 감시, 투여 방법 등 원문 참고 |
| `not_applied` | 18세 미만 등 성인 기준 계산을 적용하지 않은 이유. 나이를 모르면 `missing`에 `age` |
| `alert` | 충족된 경고 중 가장 높은 단계(`contraindicated` > `high` > `caution`/`medium` > `info`), 1일 최대 초과는 `high` |
| `region` / `region_label` | 기준이 된 출처의 나라(현재 용량 규칙은 전부 국외 — 미국 FDA 라벨·국제 지침) |
| `alert_note` | 말뭉치 규칙의 원문 주석(병용 약 조정, 병원 프로토콜 우선 등) |

- 값은 출처(허가사항·지침)의 공식·구간을 이 환자 입력값에 적용한 결과이며 처방 지시가 아니다. 답변 본문은 `용량 참고` 항목에 출처명(`region_label`·출처 제목, 예: "미국 FDA 허가사항 기준")과 입력값을 함께 쓰고, 처방하라는 표현을 쓰지 않는다.
- 현재 말뭉치의 용량 규칙은 전부 `review_status: draft`이고 출처가 국외(미국 FDA 라벨·국제 지침)다. `AX_G_EVIDENCE_INCLUDE_UNREVIEWED=true`일 때만 쓰인다.
- 채팅에서도 질문에 `용량`, `투여량`, `감량`, `증량`, `mg/kg`, `신기능 조정` 등이 있으면 현재 처방 약의 용량 결과를 답변에 반영한다.

`assessment.items` 항목:

| 필드 | 의미 |
|---|---|
| `kind` | `diagnosis`(진단 기준), `workup`(검사), `referral`(협진·의뢰), `monitoring`(추적 검사) |
| `status` | `met`: 규칙 조건 충족. `possible`: 일부 조건(진단 기록·처방·검사값·입력 소견)이 맞고 `missing` 정보가 확인되지 않음 — 조건부 제안 |
| `matched` / `missing` | 이 환자에게 맞은 조건 / 확인하면 판정이 바뀌는 정보(`kind`: `value`·`finding`·`event` 등) |
| `tests` | 검사 개념 `id`, 한국어 `name`, `category`(검체검사·영상검사·내시경검사·조직검사·기능·진찰 검사·점수·위험도 평가 등), `reason` |
| `diagnosis` / `already_recorded` | 진단 기준 충족 시 진단명·KCD, 이미 EMR에 기록된 진단인지 |
| `review_status`, `sources`, `conflicts`, `strength` | 검수 상태(데이터), 출처(제목·위치·링크·라이선스·지역, 국내 우선 정렬), 지침 간 차이, 권고 강도 |
| `region`, `region_label` | 규칙 출처의 지역(국내 > 미국 > 유럽 > 그 밖) |
| `priority`, `superseded_by` | `primary`: 권고로 쓰는 항목. `reference`: 같은 주제에 국내 기준(`superseded_by`)이 있는 국외 기준 — 권고가 아니라 참고로만 표시 |
| `evidence_refs` | `evidence[].n` 번호. 답변의 `[근거 n: 출처명]`과 같다 |

- 정렬: `primary` → `reference`, 그 안에서 충족(`met`) → 조건부(`possible`), 같은 상태 안에서는 진단 기록·처방·검사값에 근거한 항목이 나이만 맞는 선별 항목보다 앞선다. `possible`은 최대 12개.
- 답변 본문 표시: `[근거 n: 출처명]`(근거 문단), `[출처: 출처명]`(근거 문단 없이 규칙 출처만 있는 항목), `[말뭉치 규칙]`(출처 제목도 없는 항목). 검수 여부(`미검수`)나 참고용 경고는 본문에도 응답 필드에도 넣지 않는다. 기본 설정(`AX_G_ATTRIBUTED_SOURCES_ONLY=true`)에서는 말뭉치 규칙·근거로 뒷받침되는 제안만 쓴다. 이 설정을 끄면 말뭉치에 없는 AI 제안이 `[AI 일반 지식·출처 없음]` 표시와 함께 들어갈 수 있다.
- 규칙은 근거 인용과 같은 게이트를 지난다(A등급 출처 전부·원문 확인·폐기 제외). 미검수 규칙은 `AX_G_EVIDENCE_INCLUDE_UNREVIEWED=true`일 때만 쓴다. 쓸 규칙이 없으면 `503 RECOMMENDATION_UNAVAILABLE`.

채팅에서도 질문에 `추천`, `감별`, `의심`, `어떤 검사`, `필요한 검사`, `추가 검사`, `협진`, `의뢰` 등이 있으면 같은 규칙 평가 결과(EMR과 질문에서 인식한 사실)를 답변에 반영하고, 관련 근거를 `evidence` 앞쪽에 최대 4개 넣는다.

## 음성 질의 전사 (선택 기능)

`POST /internal/v1/transcriptions`는 의사가 말로 한 질문을 글자로 바꿔 돌려준다. 답변은 만들지 않는다. Bridge 화면이 전사문을 보여 주고, 의사가 확인·수정한 뒤 기존 `/internal/v1/clinical-chat/stream`(또는 추천 API의 `question`)으로 보낸다. 환자 문맥을 읽거나 저장하지 않으며 `patient_id`를 받지 않는다. 서버 설정 `AX_G_STT_PROVIDER`가 `none`(기본)이면 꺼져 있고 `503 STT_UNAVAILABLE`을 반환한다. 엔진은 OpenAI 전사 API 또는 별도 GPU 서버의 Whisper이며, 어느 쪽이든 요청·응답 형식은 같다.

요청(JSON, 정의되지 않은 필드는 400):

| 필드 | 필수 | 설명 |
|---|---|---|
| `audio_base64` | 예 | 녹음 파일의 base64(`data:audio/...;base64,` 접두사 허용). 기본 최대 10MB(복호화 기준, 서버 설정 `AX_G_STT_MAX_AUDIO_BYTES`, 상한 25MB) |
| `audio_format` | 예 | `webm`·`ogg`·`wav`·`mp3`·`m4a`·`mp4`·`flac`. 파일 앞부분 서명과 맞아야 한다 |
| `language` | 아니요 | 소문자 2자 언어 코드. 기본 `ko` |

```json
{"audio_base64": "GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQRChYEC...", "audio_format": "webm"}
```

응답(200, JSON):

```json
{"text": "[이름]님 eGFR 45인데 메트포르민 계속 써도 될까?", "language": "ko", "provider": "openai", "model": "gpt-4o-transcribe", "removed_segments": 0, "redaction_count": 1}
```

- `text`: 서버가 정리·비식별화한 전사문. 무음에서 Whisper가 지어내는 방송 자막 문구("시청해 주셔서 감사합니다" 등)와 같은 문장·단어의 반복을 지우고(`removed_segments`), 주민등록번호·전화번호·이메일·등록번호·생년월일·이름(`성함은 …`, `…님`, `… 씨`)을 `[주민등록번호]`·`[전화번호]`·`[이메일]`·`[등록번호]`·`[생년월일]`·`[이름]`으로 바꾼다(`redaction_count`). 약품명·숫자·단위는 고치지 않는다. 비식별화 전 전사문은 돌려주지 않는다.
- 비식별화는 규칙 기반이라 문맥 없이 말한 이름("철수가 열이 나요")은 가리지 못한다. 약품명·용량을 잘못 들을 수도 있으므로 화면에서 의사가 확인한 뒤 질문으로 보낸다.
- `provider`: `openai` · `openai_compatible`(로컬 Whisper).
- 브라우저 녹음 기본 형식은 `webm`(opus)이다. GPU 서버의 Whisper가 `webm`을 읽지 못하면 `502 STT_FAILED`가 나므로, 그 구성에서는 `wav` 또는 `ogg`로 녹음한다.

## 오류

오류 응답은 JSON 형식이다.

```json
{"code": "EMR_UNAVAILABLE", "message": "환자 EMR 정보를 준비할 수 없습니다."}
```

| HTTP 상태 | code | 조건 |
|---:|---|---|
| 400 | `INVALID_REQUEST` | 필수 필드 누락, 형식 오류 또는 허용되지 않은 필드 |
| 403 | `PATIENT_MISMATCH` | 요청과 EMR의 환자 ID 불일치 |
| 404 | `PATIENT_CONTEXT_NOT_READY` | 준비되지 않았거나 보관 기간(기본 12시간)이 지난 환자의 채팅 요청 |
| 502 | `EMR_UNAVAILABLE` | 전달된 EMR 검증 실패 또는 사용 중인 Redis 문맥 저장소 작업 실패 |
| 502 | `AI_PROVIDER_UNAVAILABLE` | AI 설정 부재, AI 호출 또는 응답 검증 실패 |
| 503 | `RECOMMENDATION_UNAVAILABLE` | 추천 규칙이 꺼져 있거나 사용할 수 있는 규칙이 없음(미검수 미허용 등) |
| 400 | `INVALID_AUDIO` | 음성 base64 오류, 크기 초과, `audio_format`과 파일 서명 불일치(음성 전사) |
| 422 | `SPEECH_NOT_RECOGNIZED` | 정리 후 남은 말이 없음(무음·자막 문구뿐, 음성 전사) |
| 502 | `STT_FAILED` | 음성 인식 엔진 호출 실패·시간 초과(음성 전사, 재시도하지 않음) |
| 503 | `STT_UNAVAILABLE` | 음성 입력이 꺼져 있음(`AX_G_STT_PROVIDER=none`) 또는 OpenAI 키 없음 |
| 500 | `INTERNAL_ERROR` | 예상하지 못한 서버 오류 |

`GET /health` 성공 응답은 `{"status":"ok"}`다. 프로세스의 응답 여부만 확인하며 AI Provider, Redis, 말뭉치 DB의 준비 상태를 보장하지 않는다. 자동 생성 API 스키마(요청 본문)는 `/docs`와 `/openapi.json`에서 확인할 수 있다. SSE `meta.assessment`의 구조는 `docs/assessment_schema.md`에 있다.

`GET /ready`는 AI 호출 요청을 처리할 준비가 됐는지 확인한다. AI 설정이 있고 환자 문맥 저장소(메모리 또는 Redis)가 응답하면 200, 아니면 503이며 본문 형식은 같다.

```json
{
  "status": "ready",
  "ai_provider": "configured",
  "patient_context_store": {"backend": "redis", "reachable": true},
  "corpus": {"backend": "postgres", "database_reachable": true, "release_id": 3, "evidence_chunks": 812, "rules": 140, "dur_dataset_id": 2},
  "stt": "disabled"
}
```

- `status`: `ready` · `not_ready`. 503 조건은 `ai_provider: not_configured` 또는 `patient_context_store.reachable: false`다.
- `corpus.backend`: `postgres`(DB 활성 릴리스) · `files`(파일 말뭉치 — DB 미설정이거나 기동 시 연결 실패로 대체) · `none`(근거·규칙 없음).
- `corpus.database_reachable`: 말뭉치 DB가 지금 응답하는지(`null`: DB 미사용). `false`여도 메모리 스냅샷으로 계속 답하므로 503으로 보지 않는다. 의미 검색과 릴리스·DUR 갱신만 DB가 돌아올 때까지 멈춘다.
- AI Provider의 실제 연결은 확인하지 않는다(외부 호출이 필요하다). 설정 여부만 본다.
- `stt`: 음성 입력 `disabled`(꺼짐 또는 키 없음) · `configured`. 선택 기능이라 `status`에 영향을 주지 않으며, STT 엔진 연결도 확인하지 않는다.
