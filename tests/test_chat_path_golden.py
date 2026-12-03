"""R-N22·R-N23(P-55): 챗봇 경로의 기준 출력 — 내부 구조를 정리해도 API 응답·Provider 입력·서버 블록은 같아야 한다.

사례마다 SSE ``meta``, Provider가 받은 요청(작업 이름·지시문·본문), 이어 붙인 스트림 텍스트(DUR·기록 블록 포함)를
``tests/fixtures/chat_path_golden.json``과 비교한다. ``prompt_version``은 프롬프트 파일 해시라 비교하지 않는다.

기대값을 다시 만들려면 ``AX_G_UPDATE_GOLDEN=1 uv run pytest tests/test_chat_path_golden.py``를 실행하고,
바뀐 이유를 커밋 메시지에 적는다(동작을 바꾸지 않는 정리라면 기대값은 바뀌지 않아야 한다).
"""

from __future__ import annotations

import json
import os
import shutil
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from ax_g_ai.adapters.main_bridge import RawEmrPayloadMapper
from ax_g_ai.api import create_app
from ax_g_ai.prompts.clinical import ModelProfile
from ax_g_ai.services.clinical_chat import ClinicalChatService
from ax_g_ai.services.clinical_evidence import InMemoryEvidenceIndex
from ax_g_ai.services.corpus_snapshot import CorpusSnapshot, StaticCorpus
from ax_g_ai.services.patient_context_store import PatientContextStore
from ax_g_ai.services.ports import OpenAIRequest
from tests.services.test_clinical_recommendation import RULES, recommender, source
from tests.services.test_dur_check import checker_from_snapshot, fixture_snapshot
from tests.sse import parse_sse

GOLDEN = Path(__file__).parent / "fixtures" / "chat_path_golden.json"
UPDATE = os.getenv("AX_G_UPDATE_GOLDEN") == "1"

# 병용금기 쌍(클래리정 + 심바정), 처방일 있는 행과 없는 행.
PRESCRIPTIONS = [
    {"medCode": "111111111", "medName": "클래리정", "dosage": 500, "unit": "mg", "frequency": 2, "prescriptionDate": "2026-09-01"},
    {"medCode": "222222222", "medName": "심바정", "dosage": 20, "unit": "mg", "frequency": 1},
]
ANSWER = ("검토 결과를 정리했습니다.", " 기록을 함께 확인해 주세요.")


class RecordingProvider:
    """모든 요청을 기록하고, 소견 추출에는 고정 JSON을, 그 밖에는 검증을 통과하는 고정 문장을 돌려준다."""

    def __init__(self) -> None:
        self.requests: list[OpenAIRequest] = []

    async def respond_structured(self, request: OpenAIRequest, output_type):
        self.requests.append(request)
        return output_type.model_validate_json('{"present":["hematochezia"],"absent":[]}')

    async def stream(self, request: OpenAIRequest):
        self.requests.append(request)
        for delta in ANSWER:
            yield delta


def _client(provider: RecordingProvider, dur_dir: Path, profile: ModelProfile = "compact") -> TestClient:
    evidence = InMemoryEvidenceIndex.from_records(RULES["chunks.jsonl"], {}, include_unreviewed=True)
    rules = recommender(dur=checker_from_snapshot(dur_dir))
    service = ClinicalChatService(provider, model_profile=profile)  # type: ignore[arg-type]
    corpus = StaticCorpus(CorpusSnapshot(evidence, rules))
    return TestClient(create_app(service, RawEmrPayloadMapper(), PatientContextStore(), corpus=corpus))


def _record(api: TestClient, provider: RecordingProvider, path: str, body: dict[str, Any]) -> dict[str, Any]:
    """한 요청의 SSE ``meta``·텍스트와 그 요청 동안 Provider가 받은 요청들."""
    start = len(provider.requests)
    response = api.post(path, json=body)
    assert response.status_code == 200, response.text
    events = parse_sse(response.text)
    meta = next(data for name, data in events if name == "meta")
    text = "".join(data["text"] for name, data in events if name == "delta")
    assert events[-1][0] == "done", events[-1]
    return {
        "meta": meta,
        "text": text,
        "requests": [{"operation": request.operation, "instructions": request.instructions, "input": request.input}
                     for request in provider.requests[start:]],
    }


def prompt_rules(case: dict[str, Any]) -> dict[str, Any]:
    """사례의 마지막 Provider 요청에 실린 규칙 평가 데이터(한국어 항목 이름)."""
    section = case["requests"][-1]["input"].split("[말뭉치 규칙 평가 결과", 1)[1]
    return json.loads(next(line for line in section.split("\n") if line.startswith("{")))


def observe() -> dict[str, Any]:
    """모든 사례를 실행해 관찰값을 사례 이름별로 돌려준다."""
    dur_dir = fixture_snapshot()
    try:
        results: dict[str, Any] = {}
        for profile in ("compact", "capable"):
            provider = RecordingProvider()
            api = _client(provider, dur_dir, profile)  # type: ignore[arg-type]
            payload = {"patient_id": "pid-1", "emr_payload": {"data": source(medicineDtailList=PRESCRIPTIONS)}}
            results[f"{profile}/prepare"] = _record(api, provider, "/internal/v1/patient-context/stream", payload)
            results[f"{profile}/summary_once"] = _record(api, provider, "/internal/v1/emr-summary/stream", payload)
            questions = {
                "chat_rules": "추천 검사는?",  # 진단·검사 질문 → 규칙 항목 전체
                "chat_medication": "levofloxacin 추가해도 될까요?",  # 약 질문 → DUR·용량만
                "chat_other": "SOAP으로 정리해줘",  # 그 밖의 질문 → 현재 처방 DUR만
                "chat_dur_only": "DUR 확인해줘",  # DUR만 묻는 질문 → 서버 답변
            }
            for name, question in questions.items():
                results[f"{profile}/{name}"] = _record(
                    api, provider, "/internal/v1/clinical-chat/stream", {"patient_id": "pid-1", "question": question},
                )
            results[f"{profile}/recommendation"] = _record(api, provider, "/internal/v1/clinical-recommendations/stream", {
                "patient_id": "pid-1", "clinical_note": "3일 전부터 혈변", "question": "추가 검사 의견",
            })
        return results
    finally:
        shutil.rmtree(dur_dir.parent)


class ChatPathGoldenTest(unittest.TestCase):
    maxDiff = None

    def test_outputs_match_the_recorded_baseline(self) -> None:
        observed = json.loads(json.dumps(observe(), ensure_ascii=False))
        if UPDATE or not GOLDEN.exists():
            GOLDEN.parent.mkdir(exist_ok=True)
            GOLDEN.write_text(json.dumps(observed, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            if not UPDATE:
                self.fail(f"기준 출력이 없어 새로 만들었다: {GOLDEN}. 내용을 확인한 뒤 다시 실행한다")
        expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(sorted(observed), sorted(expected))
        for case in expected:
            for part in ("meta", "text", "requests"):
                with self.subTest(case=case, part=part):
                    self.assertEqual(observed[case][part], expected[case][part])

    def test_evidence_json_is_built_once_per_request(self) -> None:
        # R-N23·D-45: SSE meta, the prompt and sentence verification share one numbered-evidence list.
        from ax_g_ai.services import clinical_grounding

        dur_dir = fixture_snapshot()
        self.addCleanup(shutil.rmtree, dur_dir.parent)
        provider = RecordingProvider()
        api = _client(provider, dur_dir)
        api.post("/internal/v1/patient-context/stream",
                 json={"patient_id": "pid-1", "emr_payload": {"data": source(medicineDtailList=PRESCRIPTIONS)}})
        for path, body in (("/internal/v1/clinical-chat/stream", {"patient_id": "pid-1", "question": "추천 검사는?"}),
                           ("/internal/v1/clinical-recommendations/stream", {"patient_id": "pid-1", "question": "추가 검사 의견"})):
            with self.subTest(path=path), patch.object(clinical_grounding, "evidence_payload",
                                                       wraps=clinical_grounding.evidence_payload) as built:
                events = parse_sse(api.post(path, json=body).text)
                self.assertTrue(next(data for name, data in events if name == "meta")["evidence"])
                self.assertEqual(built.call_count, 1)

    def test_the_baseline_covers_dur_rules_and_record_blocks(self) -> None:
        """기준값이 비교할 가치가 있는지: DUR 블록·규칙 결과·기록 블록·서버 답변이 실제로 들어 있다."""
        expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertIn("[처방 점검 — 심평원 DUR 목록]", expected["compact/chat_other"]["text"])
        self.assertIn("[기록 — 진단·처방]", expected["compact/prepare"]["text"])
        self.assertIn("처방일 기록 없음", expected["compact/prepare"]["text"])
        self.assertEqual(list(prompt_rules(expected["compact/chat_rules"])), ["규칙 평가 항목", "검사값 해석", "DUR 점검 결과"])
        self.assertEqual(list(prompt_rules(expected["compact/chat_medication"])), ["DUR 점검 결과"])
        self.assertIn("levofloxacin", expected["compact/chat_medication"]["text"])
        self.assertIn("items", expected["compact/recommendation"]["meta"]["assessment"])
        self.assertEqual(expected["compact/chat_dur_only"]["requests"], [])
        self.assertEqual([r["operation"] for r in expected["capable/chat_dur_only"]["requests"]], ["dur_commentary_stream"])
        self.assertTrue(expected["compact/chat_rules"]["meta"]["evidence"])


if __name__ == "__main__":
    unittest.main()
