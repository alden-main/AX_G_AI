-- AX-G 공개 약·상병 데이터(심평원 약가마스터·상병마스터, 식약처 e약은요) 서빙 스키마 (PostgreSQL 16)
-- 말뭉치(corpus)·DUR(dur)과 같은 DB, 별도 스키마 drug_info. 설계 문서: docs/software_design.md D-33
-- 적용: ax_g_ai.pg_release 의 마이그레이션 실행기가 한 번 실행하고 drug_info.schema_version 에 1을 기록한다.
-- 이미 적용된 마이그레이션은 고치지 않는다. 스키마 변경은 다음 번호의 새 파일(0002_*.sql)로 추가한다.
--
-- 원칙
--   * 작성 원천은 공공데이터포털 원본(drug_info/)이다. 빌드 결과(data/drug_info 스냅샷)를 데이터셋 단위로 싣는다.
--   * 활성 데이터셋은 하나. 전환은 한 트랜잭션(롤백 = 이전 데이터셋 재활성화).
--   * 원천별 출처·라이선스는 dataset.sources 에 둔다. 환자 정보는 저장하지 않는다.

CREATE SCHEMA IF NOT EXISTS drug_info;
SET search_path = drug_info, public;

CREATE TABLE dataset (
    dataset_id      bigserial PRIMARY KEY,
    sources         jsonb NOT NULL,             -- 표 이름 → {id, title, url, license, region} (실린 원천만)
    built_at        timestamptz NOT NULL,
    inputs          jsonb NOT NULL,             -- 원본 파일명·SHA-256
    rejected        jsonb NOT NULL,             -- 빌드 때 제외한 건수
    counts          jsonb NOT NULL,             -- 표별 행 수
    content_sha256  text NOT NULL,
    loaded_at       timestamptz NOT NULL DEFAULT now(),
    is_active       boolean NOT NULL DEFAULT false
);
CREATE UNIQUE INDEX dataset_one_active ON dataset (is_active) WHERE is_active;

-- ── 9자리 제품코드(처방전·EMR medCode) → 식약처 품목기준코드 (약가마스터) ──────
CREATE TABLE product_item (
    dataset_id      bigint NOT NULL REFERENCES dataset ON DELETE CASCADE,
    product_code    text NOT NULL,
    item_seq        text NOT NULL,
    product_name    text,
    PRIMARY KEY (dataset_id, product_code)
);

-- ── 품목기준코드 → 일반인용 약 정보 (e약은요, 태그만 지운 원문) ─────────────
CREATE TABLE easy_drug (
    dataset_id      bigint NOT NULL REFERENCES dataset ON DELETE CASCADE,
    item_seq        text NOT NULL,
    item_name       text,
    company         text,
    efficacy        text,
    usage           text,
    warning         text,
    precautions     text,
    interactions    text,
    side_effects    text,
    storage         text,
    updated         text,
    PRIMARY KEY (dataset_id, item_seq)
);

-- ── 상병 코드(대문자·점 없음) → 이름 (상병마스터, KCD 기반) ──────────────────
CREATE TABLE disease (
    dataset_id      bigint NOT NULL REFERENCES dataset ON DELETE CASCADE,
    code            text NOT NULL,
    name_ko         text NOT NULL,
    name_en         text,
    PRIMARY KEY (dataset_id, code)
);
