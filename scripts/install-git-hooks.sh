#!/usr/bin/env bash
# 이 저장소의 git 훅(scripts/git-hooks)을 켠다(D-25). PC마다 한 번 실행한다.
# 켜면 배포 대상 파일을 바꾼 커밋마다 dist/bundles/에 배포 압축 파일이 만들어진다(외부로 올리지 않음).
# 끄기: git config --unset core.hooksPath
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

# core.hooksPath를 바꾸면 .git/hooks의 훅은 더 이상 실행되지 않는다.
existing=$(find "$(git rev-parse --git-dir)/hooks" -type f ! -name '*.sample' 2>/dev/null || true)
if [[ -n $existing ]]; then
  printf '주의: 아래 훅은 더 이상 실행되지 않습니다. 필요하면 scripts/git-hooks로 옮기세요.\n%s\n' "$existing"
fi

chmod +x scripts/git-hooks/* scripts/build-commit-bundle.sh
git config core.hooksPath scripts/git-hooks
printf 'git 훅을 켰습니다(core.hooksPath=scripts/git-hooks).\n결과: %s/dist/bundles/  로그: dist/bundles/build.log\n' "$root"
