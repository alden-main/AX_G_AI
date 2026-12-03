"""R-F41·R-N19: 임상 compose의 음성 입력 설정(기본 꺼짐, 비밀값은 .env에만)을 파일에서 확인한다(Docker 없이)."""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML은 의존성 트리에 있지만 직접 의존성은 아니다
    yaml = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    """Compose 파일을 읽는다(``compose.yaml``에는 ``!override`` 같은 태그가 없어 SafeLoader로 충분하다)."""
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


@unittest.skipIf(yaml is None, "PyYAML not installed")
class SpeechComposeTest(unittest.TestCase):
    def test_clinical_service_keeps_speech_off_by_default_and_passes_engine_settings_from_the_shell(self) -> None:
        environment = load("compose.yaml")["services"]["ax-g-ai"]["environment"]
        self.assertEqual(environment["AX_G_STT_PROVIDER"], "${AX_G_STT_PROVIDER:-none}")
        self.assertEqual(environment["AX_G_STT_URL"], "${AX_G_STT_URL:-}")
        self.assertEqual(environment["AX_G_STT_MODEL"], "${AX_G_STT_MODEL:-}")
        self.assertEqual(environment["AX_G_STT_REQUIRE_LOCAL"], "${AX_G_STT_REQUIRE_LOCAL:-false}")
        # 키는 compose 값으로 넘기지 않는다(env_file .env에만).
        self.assertNotIn("AX_G_STT_SECRET", environment)

    def test_env_example_lists_the_stt_secret_without_a_value(self) -> None:
        lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        self.assertIn("AX_G_STT_SECRET=", lines)
        self.assertFalse(any(line.startswith("AX_G_STT_PROVIDER=") for line in lines))


if __name__ == "__main__":
    unittest.main()
