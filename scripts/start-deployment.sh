#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# openai: 외부 AI 제공자 / local: LLM_MODEL을 보고 vLLM·SGLang 중 하나를 고름 / vllm·sglang: 엔진 지정
# --redis: 공유 문맥 저장소(compose.redis.yaml) / --observability: AI 호출 추적 화면 Phoenix(compose.observability.yaml)
usage() { echo "사용법: $0 [openai|local|vllm|sglang] [--redis] [--observability]" >&2; exit 1; }
mode=${1:-openai}
case "$mode" in openai|local|vllm|sglang) ;; *) usage ;; esac
redis=0
observability=0
for option in "${@:2}"; do
  case "$option" in
    --redis) redis=1 ;;
    --observability) observability=1 ;;
    *) usage ;;
  esac
done

if [[ ! -f .env ]]; then
  cp .env.example .env
  chmod 600 .env
  printf '\n.env를 생성했습니다. OPENAI_API_KEY와 CORPUS_DB_PASSWORD를 입력한 뒤 이 스크립트를 다시 실행하세요.\nRedis 사용 시 REDIS_PASSWORD도 설정하세요.\n' >&2
  exit 1
fi
image=$(cat image-tag.txt)
# 패키지 이미지와 모든 Compose 서비스가 같은 태그를 사용하도록 셸 환경에서 우선 지정한다.
export AX_G_AI_IMAGE="$image"

# 셸이나 .env에서 이미 지정한 값은 그대로 둔다.
is_set() { [[ -n ${!1:-} ]] || grep -Eq "^[[:space:]]*(export[[:space:]]+)?$1=" .env; }
# 셸 값, 없으면 .env의 마지막 값(따옴표 제거)을 출력한다.
env_value() {
  if [[ -n ${!1:-} ]]; then printf '%s' "${!1}"; return; fi
  # Windows에서 편집한 .env의 CR은 지운다.
  sed -nE "s/^[[:space:]]*(export[[:space:]]+)?$1=//p" .env | tr -d '\r' | tail -n 1 | sed -E "s/^[\"'](.*)[\"'][[:space:]]*$/\1/"
}

# SGLang으로만 띄울 수 있는 모델(Hugging Face 모델 ID의 셸 glob). 그 밖의 모델은 vLLM으로 띄운다.
# learning-unit/L1-*: GravityMoE 구조(vLLM 미지원, SGLang fork 필요 → docker/sglang-gravity).
SGLANG_MODEL_PATTERNS=('learning-unit/L1-*')
engine_for_model() {
  local pattern
  for pattern in "${SGLANG_MODEL_PATTERNS[@]}"; do
    # shellcheck disable=SC2053  # 의도적인 glob 비교
    if [[ $1 == $pattern ]]; then echo sglang; return; fi
  done
  echo vllm
}

args=(-f compose.yaml)
engine=
if [[ $mode != openai ]]; then
  model=$(env_value LLM_MODEL)
  [[ -n $model ]] || model=$(env_value VLLM_MODEL)  # 이전 설정 이름
  case "$mode" in
    # 기본 자체 모델은 L1(SGLang)이다. 다른 모델은 셸의 LLM_MODEL로 지정한다.
    local) model=${model:-learning-unit/L1-16B-A3B}; engine=$(engine_for_model "$model") ;;
    *)
      engine=$mode
      if [[ -n $model && $(engine_for_model "$model") != "$engine" ]]; then
        printf '경고: %s 모델은 보통 %s 엔진으로 띄웁니다. 지정한 %s 엔진으로 계속합니다.\n' "$model" "$(engine_for_model "$model")" "$engine" >&2
      fi
      ;;
  esac
  if [[ -z $model ]]; then
    case "$engine" in vllm) model=Qwen/Qwen3-32B-AWQ ;; sglang) model=learning-unit/L1-16B-A3B ;; esac
  fi
  export LLM_MODEL="$model"
  # 응답 모델 이름: 지정이 없으면 모델 ID의 마지막 부분을 소문자로 쓴다(Qwen/Qwen3-32B-AWQ → qwen3-32b-awq).
  if [[ -z $(env_value AI_MODEL) ]]; then
    served=${model##*/}
    export AI_MODEL="$(printf '%s' "$served" | tr '[:upper:]' '[:lower:]')"
  fi
  # 모델 카드 권장 설정(셸·.env에 이미 있으면 그 값을 쓴다). compose 파일은 모델별로 나눌 수 없어 여기서 정한다.
  case "$model" in
    learning-unit/L1-30B-*)
      # 정렬 학습한 신원 문장을 지시문 앞에, 반복 억제 1.05(1.0이면 긴 답변에서 구절 반복), 결정적 임상 작업은 온도 0.
      is_set AI_SYSTEM_PROMPT_PREFIX || export AI_SYSTEM_PROMPT_PREFIX="You are Chain-of-Evidence, a medical AI assistant developed by Lunit."
      is_set AI_REPETITION_PENALTY || export AI_REPETITION_PENALTY=1.05
      is_set AI_TEMPERATURE || export AI_TEMPERATURE=0
      # 30B는 DUR 경고의 임상적 의미와 검토 선택지(근거 포함)를 쓸 수 있는 capable 프로필로 띄운다.
      is_set AX_G_MODEL_PROFILE || export AX_G_MODEL_PROFILE=capable
      # 환자 요약(첫 화면)과 DUR 해설은 사고 없이 보낸다(요약 첫 글자 p50 8~10초, p90 약 20초였음).
      is_set AI_NO_THINKING_OPERATIONS || export AI_NO_THINKING_OPERATIONS=one_shot_patient_summary_stream,dur_commentary_stream
      ;;
    Qwen/Qwen3-*)
      # L1-30B와 같은 원칙: capable 프로필, 환자 요약·DUR 해설만 사고 끄고 나머지는 사고 사용(D-48).
      # 온도는 모델 카드 사고 모드 권장값 0.6(카드가 온도 0을 성능 저하·끝없는 반복 때문에 금지). top_p·top_k는 generation_config 값.
      is_set AX_G_MODEL_PROFILE || export AX_G_MODEL_PROFILE=capable
      is_set AI_DISABLE_THINKING || export AI_DISABLE_THINKING=false
      is_set AI_TEMPERATURE || export AI_TEMPERATURE=0.6
      is_set AI_NO_THINKING_OPERATIONS || export AI_NO_THINKING_OPERATIONS=one_shot_patient_summary_stream,dur_commentary_stream
      ;;
  esac
  # 사고 길이 상한이 있을 때만 SGLang 처리기 허용 옵션을 켠다(요청의 처리기를 역직렬화하므로 기본은 끔).
  budget=$(env_value AI_THINKING_BUDGET || true)
  if [[ $engine == sglang && -n $budget ]] && ! is_set SGLANG_LOGIT_PROCESSOR_FLAG; then
    export SGLANG_LOGIT_PROCESSOR_FLAG=--enable-custom-logit-processor
  fi
  args+=(-f "compose.$engine.yaml")
  printf '추론 서버: %s (모델 %s, 응답 이름 %s)\n' "$engine" "$LLM_MODEL" "$(env_value AI_MODEL)"
  temperature=$(env_value AI_TEMPERATURE || true)
  penalty=$(env_value AI_REPETITION_PENALTY || true)
  prefix=$(env_value AI_SYSTEM_PROMPT_PREFIX || true)
  printf '샘플링: 온도 %s, 반복 억제 %s, 지시문 앞 문장 %s\n' "${temperature:-compose 기본값}" "${penalty:-보내지 않음}" "${prefix:-없음}"
  # 사고 모드 기본값은 compose 파일마다 다르다(SGLang 켬, vLLM 끔).
  thinking_off=$(env_value AI_DISABLE_THINKING || true)
  [[ -n $thinking_off ]] || { [[ $engine == vllm ]] && thinking_off=true || thinking_off=false; }
  no_thinking=$(env_value AI_NO_THINKING_OPERATIONS || true)
  if [[ $thinking_off == true ]]; then
    printf '사고: 모든 작업에서 끔\n'
  else
    printf '사고 끄는 작업: %s\n' "${no_thinking:-없음(모든 작업 사고 사용)}"
  fi
  printf '사고 길이 상한: %s\n' "${budget:+$budget 토큰(SGLang 처리기 허용 켬)}${budget:-없음}"

  # compose.<엔진>.yaml의 `!override`는 Docker Compose 2.24.4 이상에서 동작한다.
  compose_version=$(docker compose version --short 2>/dev/null || true)
  compose_version=${compose_version#v}
  if [[ -z $compose_version ]] || [[ $(printf '%s\n%s\n' 2.24.4 "$compose_version" | sort -V | head -n 1) != 2.24.4 ]]; then
    printf 'Docker Compose 2.24.4 이상이 필요합니다(현재: %s).\n' "${compose_version:-확인 불가}" >&2
    exit 1
  fi
fi
if [[ $redis == 1 ]]; then args+=(-f compose.redis.yaml); fi
if [[ $observability == 1 ]]; then args+=(-f compose.observability.yaml); fi

# 압축파일에 들어 있는 외부 이미지(PostgreSQL, 임베딩 서버, SGLang)와 KURE-v1 모델을 쓴다(외부 접속 없이 기동).
# SGLang 이미지는 크므로 SGLang으로 띄울 때만 적재한다.
bundled_images=()
names=(postgres embedding)
if [[ $engine == sglang ]]; then names+=(sglang); fi
if [[ $observability == 1 ]]; then names+=(phoenix); fi
for name in "${names[@]}"; do
  [[ -f $name-image.tar ]] || continue
  bundled_images+=("$name-image.tar")
  var=$(printf '%s' "$name" | tr '[:lower:]' '[:upper:]')_IMAGE
  is_set "$var" || export "$var=$(cat "$name-image.txt")"
done
if [[ -d hf-cache/models--nlpai-lab--KURE-v1 ]] && ! is_set EMBEDDING_CACHE_DIR; then
  export EMBEDDING_CACHE_DIR="$PWD/hf-cache"
  is_set EMBEDDING_HF_HUB_OFFLINE || export EMBEDDING_HF_HUB_OFFLINE=1
fi

docker compose "${args[@]}" config --quiet
# 실제로 적용될 모델 프로필(셸·.env 지정과 compose 파일 기본값을 반영한 값)을 보여 준다.
profile=$(docker compose "${args[@]}" config 2>/dev/null \
  | sed -nE 's/^[[:space:]]*AX_G_MODEL_PROFILE:[[:space:]]*["'\'']?([^"'\'']*)["'\'']?[[:space:]]*$/\1/p' | head -n 1)
case "$profile" in
  compact) printf '모델 프로필: compact (자체 모델용 — 본문의 DUR 판단 금지, DUR만 묻는 질문은 서버가 답함)\n' ;;
  capable) printf '모델 프로필: capable (고성능 모델용 — 본문에서 DUR 경고의 임상적 의미 설명 허용)\n' ;;
  *) printf '모델 프로필: 확인 불가(compose 파일에 AX_G_MODEL_PROFILE이 없어 코드 기본값 compact를 씁니다)\n' ;;
esac
docker load --input image.tar
for tarball in ${bundled_images[@]+"${bundled_images[@]}"}; do docker load --input "$tarball"; done
# 압축에 SGLang 이미지가 없고 서버에도 없으면 docker/sglang-gravity로 한 번 빌드한다(베이스 이미지 다운로드 필요).
if [[ $engine == sglang ]]; then
  sglang_image=$(docker compose "${args[@]}" config --images sglang)
  if ! docker image inspect "$sglang_image" >/dev/null 2>&1; then
    printf 'SGLang 이미지(%s)가 없어 빌드합니다.\n' "$sglang_image"
    # compose build는 buildx 플러그인이 필요할 수 있어 기본 docker build를 쓴다.
    docker build --tag "$sglang_image" docker/sglang-gravity
  fi
fi
docker compose "${args[@]}" up -d --no-build
docker compose "${args[@]}" ps -a
api_port=$(env_value AX_G_PORT || true)
printf '\n준비 상태 확인: curl --fail http://127.0.0.1:%s/ready\n로그: docker compose' "${api_port:-8500}"
printf ' %q' "${args[@]}"
printf ' logs --tail=100 ax-g-ai corpus-loader dur-loader%s\n' "${engine:+ $engine}"
if [[ $observability == 1 ]]; then
  port=$(env_value PHOENIX_PORT || true)
  trace_content=$(env_value AI_TRACE_CONTENT | tr '[:upper:]' '[:lower:]' || true)
  if [[ $trace_content == true ]]; then
    printf '추적 본문 기록: 켬(지시문·입력·응답 본문 기록 — 합성 데이터 평가에서만)\n'
  else
    printf '추적 본문 기록: 끔(토큰 수·시간만)\n'
  fi
  printf '추적 화면: http://<서버>:%s (로그인 admin@localhost / .env의 PHOENIX_ADMIN_PASSWORD, 사내 PC에서 보려면 PHOENIX_BIND=0.0.0.0)\n' "${port:-6006}"
fi
