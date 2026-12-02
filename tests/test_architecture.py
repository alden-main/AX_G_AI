"""Import rules between packages, so the layering does not drift back.

    corpus, jsonl  (standard library only: the corpus contract)
        ↑
    services       (domain and use cases; defines the provider port in services.ports)
        ↑
    adapters, corpus_store, dur_store   (implement ports, read/write external systems)
        ↑
    api, runtime   (HTTP edge and composition)

The offline loaders and build checks (corpus/DUR loaders, DUR snapshot, precomputed check) also
stay off ``services`` and ``adapters``, directly or indirectly, so they never import request-path code.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "ax_g_ai"


def imported_modules(path: Path) -> set[str]:
    """Every ``ax_g_ai`` module the file imports, at any depth (lazy imports included)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
        elif isinstance(node, ast.ImportFrom) and node.level:
            package = ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts[: -node.level])
            found.add(f"{package}.{node.module}" if node.module else package)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return {name for name in found if name == "ax_g_ai" or name.startswith("ax_g_ai.")}


def module_files(*packages: str) -> list[Path]:
    files: list[Path] = []
    for package in packages:
        target = PACKAGE / package
        files += sorted(target.rglob("*.py")) if target.is_dir() else [target.with_suffix(".py")]
    return files


class LayeringTest(unittest.TestCase):
    def assert_no_imports(self, files: list[Path], forbidden: tuple[str, ...], allowed: tuple[str, ...] = ()) -> None:
        self.assertTrue(files)
        for path in files:
            for module in imported_modules(path):
                if module.startswith(allowed):
                    continue
                with self.subTest(file=str(path.relative_to(PACKAGE)), imports=module):
                    self.assertFalse(module.startswith(forbidden), f"{path.relative_to(PACKAGE)} imports {module}")

    def test_corpus_contract_depends_on_nothing_in_the_project(self) -> None:
        self.assert_no_imports(module_files("corpus", "jsonl"), ("ax_g_ai",), allowed=("ax_g_ai.corpus",))

    def test_services_do_not_import_adapters_stores_or_the_edge(self) -> None:
        self.assert_no_imports(
            module_files("services", "prompts"),
            ("ax_g_ai.adapters", "ax_g_ai.corpus_store", "ax_g_ai.dur_store", "ax_g_ai.api", "ax_g_ai.runtime", "ax_g_ai.config"),
        )

    def test_adapters_and_stores_do_not_import_the_edge(self) -> None:
        self.assert_no_imports(module_files("adapters", "corpus_store", "dur_store"), ("ax_g_ai.api", "ax_g_ai.runtime"))

    def test_offline_loaders_do_not_import_request_path_services(self) -> None:
        # Checked in a fresh interpreter so indirect imports count too.
        modules = ["ax_g_ai.corpus_store.loader", "ax_g_ai.corpus_store.precomputed", "ax_g_ai.dur_store.loader",
                   "ax_g_ai.dur_store.snapshot"]
        script = (f"import sys; import {', '.join(modules)}; "
                  "print(','.join(sorted(m for m in sys.modules if m.startswith(('ax_g_ai.services', 'ax_g_ai.adapters')))))")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "")

    def test_api_does_not_import_the_composition_root(self) -> None:
        self.assert_no_imports(module_files("api"), ("ax_g_ai.runtime", "ax_g_ai.config"))

    def test_consumer_modules_never_reach_clinical_phi_code(self) -> None:
        # R-N18: 일반 사용자 프로필은 EMR 변환기(PHI 경계)·환자 문맥 저장소·임상 채팅·임상 API에 닿지 않는다(간접 import 포함).
        # 공용 규칙 엔진(clinical_recommendation·emr_mapping)은 DUR 점검기를 담는 스냅샷의 일부라 대상이 아니다.
        forbidden = ("ax_g_ai.adapters.main_bridge", "ax_g_ai.adapters.redis_context_store", "ax_g_ai.services.patient_context_store",
                     "ax_g_ai.services.clinical_chat", "ax_g_ai.services.clinical_grounding",
                     "ax_g_ai.services.deidentified_snapshot", "ax_g_ai.prompts.clinical", "ax_g_ai.api")
        modules = ["ax_g_ai.consumer_api", "ax_g_ai.services.consumer_health", "ax_g_ai.services.prescription",
                   "ax_g_ai.prompts.consumer", "ax_g_ai.edge", "ax_g_ai.services.answer_stream", "ax_g_ai.adapters.ncp_ocr"]
        script = (f"import sys; import {', '.join(modules)}; "
                  f"print(','.join(sorted(m for m in sys.modules if m == 'ax_g_ai.api' or m.startswith({forbidden!r}))))")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "")

    def test_speech_modules_never_reach_patient_context_or_answer_code(self) -> None:
        # R-N20: 음성 전사는 EMR 변환기·환자 문맥 저장소·답변 생성에 닿지 않는다(간접 import 포함). 전사문은 질문 초안일 뿐이다.
        forbidden = ("ax_g_ai.adapters.main_bridge", "ax_g_ai.adapters.redis_context_store", "ax_g_ai.services.patient_context_store",
                     "ax_g_ai.services.clinical_chat", "ax_g_ai.services.clinical_grounding", "ax_g_ai.services.answer_stream",
                     "ax_g_ai.adapters.provider", "ax_g_ai.api")
        modules = ["ax_g_ai.services.speech", "ax_g_ai.prompts.speech", "ax_g_ai.adapters.openai_stt"]
        script = (f"import sys; import {', '.join(modules)}; "
                  f"print(','.join(sorted(m for m in sys.modules if m == 'ax_g_ai.api' or m.startswith({forbidden!r}))))")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "")

    def test_edge_imports_no_profile_specific_code(self) -> None:
        self.assert_no_imports(module_files("edge"), ("ax_g_ai.adapters", "ax_g_ai.services", "ax_g_ai.api", "ax_g_ai.consumer_api",
                                                      "ax_g_ai.runtime", "ax_g_ai.config"))


if __name__ == "__main__":
    unittest.main()
