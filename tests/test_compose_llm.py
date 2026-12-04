"""R-F23·D-48: 자체 모델 기동 설정. vLLM 구성이 사고·온도 값을 셸에서 받고, 배포 스크립트가 모델별 권장값을 채운다(Docker 없이)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML은 의존성 트리에 있지만 직접 의존성은 아니다
    yaml = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
RECOMMENDED = ("AX_G_MODEL_PROFILE", "AI_DISABLE_THINKING", "AI_TEMPERATURE", "AI_NO_THINKING_OPERATIONS",
               "AI_REPETITION_PENALTY", "AI_SYSTEM_PROMPT_PREFIX")
NO_THINKING = "one_shot_patient_summary_stream,dur_commentary_stream"

# 스크립트가 부르는 docker를 대신한다: 버전만 답하고, `up` 때 내보낸 권장값을 파일로 남긴다.
FAKE_DOCKER = f"""#!/usr/bin/env bash
if [[ "$1 $2" == "compose version" ]]; then echo 2.30.0; exit 0; fi
for arg in "$@"; do
  if [[ $arg == up ]]; then
    for name in {' '.join(RECOMMENDED)}; do printf '%s=%s\\n' "$name" "${{!name-<unset>}}"; done > "$RECORD"
  fi
done
exit 0
"""


def load_compose(name: str) -> dict:
    """``!override`` 같은 Compose 태그는 값만 읽는다."""
    class Loader(yaml.SafeLoader):  # type: ignore[name-defined,misc]
        pass

    def untag(loader, _suffix, node):
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("!", untag)
    return yaml.load((ROOT / name).read_text(encoding="utf-8"), Loader=Loader)  # noqa: S506 - 위 SafeLoader 하위 클래스


@unittest.skipIf(yaml is None, "PyYAML not installed")
class VllmComposeTest(unittest.TestCase):
    def test_vllm_api_takes_thinking_and_sampling_settings_from_the_shell(self) -> None:
        compose = load_compose("compose.vllm.yaml")
        environment = compose["services"]["ax-g-ai"]["environment"]
        # 기본값은 지금 동작(compact, 사고 끔, 온도 미전송)이고, start-deployment.sh가 Qwen3에 권장값을 채운다.
        self.assertEqual(environment["AX_G_MODEL_PROFILE"], "${AX_G_MODEL_PROFILE:-compact}")
        self.assertEqual(environment["AI_DISABLE_THINKING"], "${AI_DISABLE_THINKING:-true}")
        self.assertEqual(environment["AI_TEMPERATURE"], "${AI_TEMPERATURE:-}")
        self.assertEqual(environment["AI_NO_THINKING_OPERATIONS"], "${AI_NO_THINKING_OPERATIONS:-}")
        # 사고를 켠 요청에 필요한 출력 상한·제한 시간·문맥 길이(SGLang 구성과 같다).
        self.assertEqual(environment["AI_MAX_OUTPUT_TOKENS"], "${AI_MAX_OUTPUT_TOKENS:-6144}")
        self.assertEqual(environment["AI_TIMEOUT_SECONDS"], "${AI_TIMEOUT_SECONDS:-120}")
        self.assertIn("--max-model-len=${VLLM_MAX_MODEL_LEN:-32768}", compose["services"]["vllm"]["command"])


@unittest.skipIf(shutil.which("bash") is None, "bash not installed")
class StartDeploymentDefaultsTest(unittest.TestCase):
    def run_script(self, model: str, env_file: str = "", **shell: str) -> dict[str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            work, bin_dir = Path(tmp) / "deploy", Path(tmp) / "bin"
            work.mkdir()
            bin_dir.mkdir()
            shutil.copy(ROOT / "scripts" / "start-deployment.sh", work)
            for name in ("compose.yaml", "compose.vllm.yaml", "compose.sglang.yaml"):
                shutil.copy(ROOT / name, work)
            (work / ".env").write_text(env_file, encoding="utf-8")
            (work / "image-tag.txt").write_text("ax-g-ai:test\n", encoding="utf-8")
            docker = bin_dir / "docker"
            docker.write_text(FAKE_DOCKER, encoding="utf-8")
            docker.chmod(docker.stat().st_mode | stat.S_IEXEC)
            record = Path(tmp) / "record.txt"
            env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HOME": tmp, "RECORD": str(record),
                   "LLM_MODEL": model, **shell}
            result = subprocess.run(["bash", "start-deployment.sh", "local"], cwd=work, env=env,
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            values = dict(line.split("=", 1) for line in record.read_text(encoding="utf-8").splitlines())
            values["_stdout"] = result.stdout
            return values

    def test_qwen3_gets_the_same_profile_and_thinking_policy_as_l1_30b(self) -> None:
        qwen = self.run_script("Qwen/Qwen3-32B-AWQ")
        l1 = self.run_script("learning-unit/L1-30B-A5B")
        for name in ("AX_G_MODEL_PROFILE", "AI_NO_THINKING_OPERATIONS"):
            self.assertEqual(qwen[name], l1[name], name)
        self.assertEqual(qwen["AX_G_MODEL_PROFILE"], "capable")
        self.assertEqual(qwen["AI_NO_THINKING_OPERATIONS"], NO_THINKING)
        self.assertEqual(qwen["AI_DISABLE_THINKING"], "false")
        # 온도는 모델 카드 권장값(Qwen3는 0을 금지), L1 전용 신원 문장·반복 억제는 채우지 않는다.
        self.assertEqual(qwen["AI_TEMPERATURE"], "0.6")
        self.assertEqual(qwen["AI_SYSTEM_PROMPT_PREFIX"], "<unset>")
        self.assertEqual(qwen["AI_REPETITION_PENALTY"], "<unset>")
        self.assertIn(f"사고 끄는 작업: {NO_THINKING}", qwen["_stdout"])

    def test_shell_and_env_file_values_win_over_the_recommendation(self) -> None:
        values = self.run_script("Qwen/Qwen3-32B-AWQ", env_file="AI_TEMPERATURE=0.3\n", AX_G_MODEL_PROFILE="compact")
        self.assertEqual(values["AX_G_MODEL_PROFILE"], "compact")
        self.assertEqual(values["AI_TEMPERATURE"], "<unset>")  # .env 값은 compose가 읽으므로 셸에 채우지 않는다
        self.assertEqual(values["AI_DISABLE_THINKING"], "false")

    def test_other_models_are_left_to_compose_defaults(self) -> None:
        for model in ("learning-unit/L1-16B-A3B", "Qwen/Qwen3.6-27B"):
            with self.subTest(model=model):
                values = self.run_script(model)
                self.assertEqual(values["AX_G_MODEL_PROFILE"], "<unset>")
                self.assertEqual(values["AI_DISABLE_THINKING"], "<unset>")
                self.assertEqual(values["AI_TEMPERATURE"], "<unset>")

    def test_vllm_without_recommendation_reports_thinking_off(self) -> None:
        values = self.run_script("Qwen/Qwen3.6-27B")
        self.assertIn("사고: 모든 작업에서 끔", values["_stdout"])


if __name__ == "__main__":
    unittest.main()
