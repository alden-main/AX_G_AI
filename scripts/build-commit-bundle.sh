#!/usr/bin/env bash
# 커밋 하나의 배포 압축 파일을 그 커밋 내용 그대로(작업 중인 미커밋 변경 없이) 만들어 dist/bundles/에 둔다(D-25).
# post-commit 훅이 백그라운드로 부르며, 직접 실행해도 된다.
#   사용법: scripts/build-commit-bundle.sh [커밋, 기본 HEAD]
# 환경 변수:
#   AX_G_BUNDLE_DIR     결과 폴더(기본 dist/bundles)
#   AX_G_BUNDLE_KEEP    남길 압축 파일 수(기본 3)
#   AX_G_BUNDLE_VERIFY  0이면 verify-deployment.sh 생략(기본 1)
#   그 밖의 값(AX_G_PLATFORM, AX_G_BUNDLE_* 등)은 build-deployment.sh가 그대로 읽는다.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out_dir=${AX_G_BUNDLE_DIR:-"$root/dist/bundles"}
keep=${AX_G_BUNDLE_KEEP:-3}
verify=${AX_G_BUNDLE_VERIFY:-1}
platform=${AX_G_PLATFORM:-linux/amd64}
arch=${platform#linux/}
model_cache=${AX_G_EMBEDDING_MODEL_CACHE:-"$root/hf-cache/models--nlpai-lab--KURE-v1"}
lock="$out_dir/.lock"
pending="$out_dir/.pending"

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

mkdir -p "$out_dir"
sha=$(git -C "$root" rev-parse --verify "${1:-HEAD}^{commit}")

# 하나만 빌드한다. 다른 빌드가 돌고 있으면 최신 요청만 남기고 끝낸다(그 빌드가 끝난 뒤 이어서 만든다).
acquire_lock() {
  if mkdir "$lock" 2>/dev/null; then
    echo $$ > "$lock/pid"
    return 0
  fi
  local owner
  owner=$(cat "$lock/pid" 2>/dev/null || true)
  if [[ -n $owner ]] && kill -0 "$owner" 2>/dev/null; then
    return 1
  fi
  log "중단된 빌드의 잠금을 회수합니다(pid ${owner:-없음})"
  rm -rf "$lock"
  mkdir "$lock" 2>/dev/null && echo $$ > "$lock/pid"
}

if ! acquire_lock; then
  echo "$sha" > "$pending"
  log "다른 빌드가 진행 중 — 끝난 뒤 만듭니다: ${sha:0:12}"
  exit 0
fi

work=""
cleanup() {
  if [[ -n $work ]]; then
    git -C "$root" worktree remove --force "$work/src" >/dev/null 2>&1 || true
    rm -rf "$work"
  fi
  rm -rf "$lock"
}
trap cleanup EXIT

# 성공하면 0. 실패해도 이 스크립트는 계속(대기 중인 다음 커밋을 만든다).
build_one() {
  local sha=$1 short=${1:0:12} name started
  if compgen -G "$out_dir/ax-g-ai-deploy-$arch-*-$short.tar.gz" >/dev/null; then
    log "이미 있습니다: $short"
    return 0
  fi
  name="ax-g-ai-deploy-$arch-$(git -C "$root" show -s --format=%cd --date=format:%Y%m%d-%H%M%S "$sha")-$short.tar.gz"
  started=$(date +%s)
  log "시작: $short ($platform)"

  work=$(mktemp -d "${TMPDIR:-/tmp}/ax-g-bundle.XXXXXX") || return 1
  git -C "$root" worktree add --detach --quiet "$work/src" "$sha" || return 1
  AX_G_EMBEDDING_MODEL_CACHE=$model_cache AX_G_PACKAGE_PATH="$work/$name" \
    "$work/src/scripts/build-deployment.sh" || return 1
  if [[ $verify == 1 ]]; then
    "$work/src/scripts/verify-deployment.sh" "$work/$name" || return 1
  fi
  # 다 만들고 검사한 뒤에만 결과 폴더로 옮긴다(실패·중단된 파일이 남지 않게).
  mv "$work/$name.sha256" "$out_dir/" && mv "$work/$name" "$out_dir/" || return 1

  git -C "$root" worktree remove --force "$work/src" >/dev/null 2>&1 || true
  rm -rf "$work"
  work=""
  log "완료: $out_dir/$name ($(du -h "$out_dir/$name" | cut -f1), $(( $(date +%s) - started ))초)"
}

prune() {
  local old
  # 이름에 커밋 시각이 들어 있어 이름 역순이 최신순이다.
  while IFS= read -r old; do
    [[ -n $old ]] || continue
    rm -f "$old" "$old.sha256"
    log "오래된 파일 삭제: $(basename "$old")"
  done < <(ls -1 "$out_dir"/ax-g-ai-deploy-"$arch"-*.tar.gz 2>/dev/null | sort -r | tail -n +$((keep + 1)))
}

while :; do
  if build_one "$sha"; then
    prune
  else
    log "실패: ${sha:0:12} (위 출력 참고)"
    if [[ -n $work ]]; then
      git -C "$root" worktree remove --force "$work/src" >/dev/null 2>&1 || true
      rm -rf "$work"
      work=""
    fi
  fi
  [[ -f $pending ]] || break
  sha=$(cat "$pending")
  rm -f "$pending"
done
