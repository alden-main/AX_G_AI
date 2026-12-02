"""R-F33~R-F35·R-N17: 일반 사용자 API(프로필 분리, 질의응답, 처방전 분석의 입력 검사·오류 코드·개인정보 최소화)."""

from __future__ import annotations

import base64
import os
import shutil
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from ax_g_ai.api import create_app
from ax_g_ai.consumer_api import create_consumer_app
from ax_g_ai.errors import OcrFailedError
from ax_g_ai.runtime import create_runtime_app
from ax_g_ai.services.consumer_health import ConsumerHealthService
from ax_g_ai.services.corpus_snapshot import CorpusSnapshot, StaticCorpus
from tests.services.test_clinical_chat import RecordingProvider
from tests.services.test_consumer_health import evidence_index
from tests.services.test_drug_info import fixture_drug_info
from tests.services.test_dur_check import checker_from_snapshot, fixture_snapshot
from tests.services.test_prescription import OCR_TEXT
from tests.sse import post_stream

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32


class FakeOcr:
    def __init__(self, text: str = OCR_TEXT, error: Exception | None = None) -> None:
        self.text, self.error = text, error
        self.calls: list[tuple[bytes, str]] = []

    async def extract_text(self, image: bytes, image_format: str) -> str:
        self.calls.append((image, image_format))
        if self.error is not None:
            raise self.error
        return self.text

    async def aclose(self) -> None:
        return None


class DurRecommender:
    """``CorpusSnapshot.recommender`` 자리에 DUR 점검기만 가진 대역."""

    def __init__(self, dur) -> None:
        self.dur = dur

    def __len__(self) -> int:
        return 0


def encoded(image: bytes) -> str:
    return base64.b64encode(image).decode()


class ConsumerApiTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = fixture_snapshot()
        self.addCleanup(shutil.rmtree, directory.parent)
        self.corpus = StaticCorpus(CorpusSnapshot(evidence_index(), DurRecommender(checker_from_snapshot(directory))))  # type: ignore[arg-type]
        self.provider = RecordingProvider(deltas=("처방된 약을 쉬운 말로 설명합니다. ", "궁금한 점은 약사에게 물어보세요."))
        self.ocr = FakeOcr()

    def client(self, *, service: bool = True, ocr: object | None = "default", max_image_bytes: int = 1024 * 1024,
               drug_info: object | None = None) -> TestClient:
        return TestClient(create_consumer_app(
            ConsumerHealthService(self.provider, drug_info=drug_info) if service else None,  # type: ignore[arg-type]
            self.ocr if ocr == "default" else ocr,  # type: ignore[arg-type]
            corpus=self.corpus, max_image_bytes=max_image_bytes,
        ))

    def test_each_profile_serves_only_its_own_routes(self) -> None:
        consumer = self.client()
        self.assertEqual(consumer.post("/internal/v1/clinical-chat/stream", json={"patient_id": "p", "question": "q"}).status_code, 404)
        self.assertEqual(consumer.post("/internal/v1/patient-context/stream", json={"patient_id": "p", "emr_payload": {}}).status_code, 404)
        self.assertEqual(consumer.get("/health").json(), {"status": "ok"})
        clinical = TestClient(create_app())
        self.assertEqual(clinical.post("/v1/consumer/health-chat/stream", json={"question": "q"}).status_code, 404)

    def test_health_chat_streams_a_verified_answer(self) -> None:
        response = post_stream(self.client(), "/v1/consumer/health-chat", json={
            "question": "목이 아파요", "history": [{"role": "user", "text": "어제부터"}]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.events[0], "meta")
        self.assertEqual(response.events[-1], "done")
        self.assertIn("약사에게 물어보세요.", response.text)
        self.assertIn("사용자: 어제부터", self.provider.requests[0].input)

    def test_invalid_requests_are_400_without_echoing_input(self) -> None:
        client = self.client()
        cases = [
            {"question": "목이 아파요", "patient_id": "p"},
            {"question": "  "},
            {"question": "q", "history": [{"role": "system", "text": "x"}]},
            {"question": "q", "history": [{"role": "user", "text": "x"}] * 11},
            {"question": "가" * 2001},
        ]
        for body in cases:
            with self.subTest(body=str(body)[:40]), self.assertLogs("uvicorn.error", level="WARNING") as logs:
                response = client.post("/v1/consumer/health-chat/stream", json=body)
            self.assertEqual((response.status_code, response.json()["code"]), (400, "INVALID_REQUEST"))
            self.assertFalse(any("목이 아파요" in line for line in logs.output))

    def test_prescription_analysis_streams_the_analysis_and_server_blocks(self) -> None:
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            response = post_stream(self.client(), "/v1/consumer/prescription-analysis", json={"image_base64": encoded(PNG)})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.ocr.calls, [(PNG, "png")])
        prescription = response.meta["prescription"]
        self.assertEqual([m["code"] for m in prescription["medicines"]], ["111111111", "222222222"])
        self.assertEqual(prescription["unmapped_codes"], ["999999999"])
        self.assertEqual(prescription["medication_alerts"]["alerts"][0]["type"], "병용금기")
        self.assertIn("[처방전 인식 결과]", response.text)
        self.assertIn("[처방 점검 — 심평원 DUR 목록]", response.text)
        # OCR 원문(이름·주민번호)은 응답·Provider 입력·로그 어디에도 없다. 로그에는 코드도 없다.
        for identifier in ("홍길동", "9001011234567", "01012345678"):
            self.assertNotIn(identifier, str(response.meta) + response.text)
            self.assertNotIn(identifier, self.provider.requests[0].input)
        self.assertFalse(any("111111111" in line or "홍길동" in line for line in logs.output))
        self.assertTrue(any("consumer_prescription_analyzed" in line and "medicines=2 unmapped=1" in line for line in logs.output))

    def test_public_drug_information_summary_and_sources_reach_meta_and_the_provider(self) -> None:
        response = post_stream(self.client(drug_info=fixture_drug_info()), "/v1/consumer/prescription-analysis",
                               json={"image_base64": encoded(PNG)})
        self.assertEqual(response.status_code, 200)
        prescription = response.meta["prescription"]
        self.assertEqual(prescription["summary"]["items"][0], {"code": "111111111", "name": prescription["medicines"][0]["product_name"],
                                                               "purpose": "이 약은 고혈압에 사용합니다."})
        self.assertEqual(prescription["summary"]["unmapped_count"], 1)
        self.assertEqual(prescription["medicines"][0]["info_source"], "mfds_easy_drug")
        self.assertEqual({source["id"] for source in prescription["sources"]},
                         {"KR-HIRA-DRUG-STANDARD-CODE", "KR-MFDS-EASY-DRUG", "KR-HIRA-DISEASE-MASTER"})
        self.assertEqual(prescription["diseases"][0]["name"], "합병증을 동반하지 않은 2형 당뇨병")
        provider_input = self.provider.requests[0].input
        self.assertIn("성인은 1회 1정, 1일 1회 복용합니다.", provider_input)
        self.assertIn("어지러움이 나타날 수 있습니다.", provider_input)
        self.assertIn("— 이 약은 고혈압에 사용합니다.", response.text)
        self.assertEqual(len(self.provider.requests), 1)  # 요약을 위한 AI 추가 호출 없음
        ready = self.client(drug_info=fixture_drug_info()).get("/ready").json()
        self.assertEqual(ready["drug_info"], {"dataset_id": 7, "product_item": 2, "easy_drug": 2, "disease": 2})
        self.assertIsNone(self.client().get("/ready").json()["drug_info"])

    def test_jpeg_and_data_urls_are_accepted(self) -> None:
        client = self.client()
        response = post_stream(client, "/v1/consumer/prescription-analysis", json={
            "image_base64": "data:image/jpeg;base64," + encoded(JPEG), "age_years": 30, "sex": "female", "pregnant": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.ocr.calls[-1], (JPEG, "jpg"))
        self.assertIn("임부금기", [alert["type"] for alert in response.meta["prescription"]["medication_alerts"]["alerts"]])

    def test_image_checks_reject_before_ocr(self) -> None:
        client = self.client(max_image_bytes=1024)
        for image_base64 in ("not base64!!", encoded(b"GIF89a" + b"\x00" * 10), encoded(PNG + b"\x00" * 2048), "===="):
            with self.subTest(image=image_base64[:12]):
                response = client.post("/v1/consumer/prescription-analysis/stream", json={"image_base64": image_base64})
                self.assertEqual((response.status_code, response.json()["code"]), (400, "INVALID_REQUEST"))
        self.assertEqual(self.ocr.calls, [])
        response = client.post("/v1/consumer/prescription-analysis/stream", json={"image_base64": encoded(PNG), "age_years": 200})
        self.assertEqual(response.status_code, 400)

    def test_ocr_and_provider_states_map_to_error_codes(self) -> None:
        image = {"image_base64": encoded(PNG)}
        cases = [
            (self.client(ocr=None), 503, "OCR_UNAVAILABLE"),
            (self.client(ocr=FakeOcr(error=OcrFailedError("ocr_timeout"))), 502, "OCR_FAILED"),
            (self.client(ocr=FakeOcr(text="  ")), 422, "PRESCRIPTION_NOT_READABLE"),
            (self.client(ocr=FakeOcr(text="처방전 홍길동 내과의원")), 422, "PRESCRIPTION_NOT_READABLE"),
            (self.client(service=False), 502, "AI_PROVIDER_UNAVAILABLE"),
        ]
        for client, status, code in cases:
            with self.subTest(code=code):
                response = client.post("/v1/consumer/prescription-analysis/stream", json=image)
                self.assertEqual((response.status_code, response.json()["code"]), (status, code))

    def test_ai_settings_missing_skips_the_ocr_call(self) -> None:
        self.client(service=False).post("/v1/consumer/prescription-analysis/stream", json={"image_base64": encoded(PNG)})
        self.assertEqual(self.ocr.calls, [])

    def test_readiness_reports_ai_ocr_and_corpus(self) -> None:
        body = self.client().get("/ready").json()
        self.assertEqual((body["status"], body["profile"], body["ai_provider"], body["ocr"]), ("ready", "consumer", "configured", "configured"))
        self.assertEqual(body["corpus"]["backend"], "files")
        response = self.client(service=False, ocr=None).get("/ready")
        self.assertEqual((response.status_code, response.json()["status"], response.json()["ocr"]), (503, "not_ready", "not_configured"))


class ConsumerRuntimeTest(unittest.TestCase):
    def test_consumer_profile_builds_the_consumer_app_without_a_context_store(self) -> None:
        environment = {"OPENAI_API_KEY": "test-key", "AX_G_API_PROFILE": "consumer"}
        with patch.dict(os.environ, environment, clear=True), TestClient(create_runtime_app()) as client:
            ready = client.get("/ready").json()
            internal = client.post("/internal/v1/clinical-chat/stream", json={"patient_id": "p", "question": "q"})
            ocr = client.post("/v1/consumer/prescription-analysis/stream", json={"image_base64": encoded(PNG)})
        self.assertEqual((ready["profile"], ready["ai_provider"], ready["ocr"]), ("consumer", "configured", "not_configured"))
        self.assertNotIn("patient_context_store", ready)
        self.assertEqual(internal.status_code, 404)
        self.assertEqual(ocr.json()["code"], "OCR_UNAVAILABLE")

    def test_consumer_with_the_patient_context_redis_url_fails_closed_as_a_consumer_app(self) -> None:
        environment = {"OPENAI_API_KEY": "test-key", "AX_G_API_PROFILE": "consumer",
                       "AX_G_PATIENT_CONTEXT_REDIS_URL": "redis://:s3cret@redis:6379/0"}
        with patch.dict(os.environ, environment, clear=True), self.assertLogs("uvicorn.error", level="WARNING") as logs:
            client = TestClient(create_runtime_app())
        self.assertFalse(any("s3cret" in line for line in logs.output))
        self.assertEqual(client.post("/internal/v1/patient-context/stream", json={}).status_code, 404)
        self.assertEqual(client.get("/ready").json()["status"], "not_ready")
        self.assertEqual(client.post("/v1/consumer/health-chat/stream", json={"question": "q"}).json()["code"], "AI_PROVIDER_UNAVAILABLE")

    def test_openai_ocr_uses_the_openai_key_and_turns_off_without_one(self) -> None:
        environment = {"OPENAI_API_KEY": "test-key", "AX_G_API_PROFILE": "consumer", "AX_G_OCR_PROVIDER": "openai"}
        with patch.dict(os.environ, environment, clear=True), TestClient(create_runtime_app()) as client:
            self.assertEqual(client.get("/ready").json()["ocr"], "configured")
        # 자체 모델 모드처럼 OpenAI 키가 없으면 OCR만 꺼진다(질의응답은 동작, 처방전 분석 503).
        environment = {"AI_PROVIDER": "openai_compatible", "AI_BASE_URL": "http://sglang:8000/v1", "AI_MODEL": "local",
                       "AX_G_API_PROFILE": "consumer", "AX_G_OCR_PROVIDER": "openai"}
        with patch.dict(os.environ, environment, clear=True), self.assertLogs("uvicorn.error", level="WARNING") as logs, \
                TestClient(create_runtime_app()) as client:
            ready = client.get("/ready").json()
            ocr = client.post("/v1/consumer/prescription-analysis/stream", json={"image_base64": encoded(PNG)})
        self.assertEqual((ready["status"], ready["ocr"]), ("ready", "not_configured"))
        self.assertEqual(ocr.json()["code"], "OCR_UNAVAILABLE")
        self.assertTrue(any("ocr_unavailable provider=openai reason=no_api_key" in line for line in logs.output))

    def test_default_profile_is_still_the_clinical_app(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), TestClient(create_runtime_app()) as client:
            ready = client.get("/ready").json()
            consumer = client.post("/v1/consumer/health-chat/stream", json={"question": "q"})
        self.assertIn("patient_context_store", ready)
        self.assertNotIn("profile", ready)
        self.assertEqual(consumer.status_code, 404)


if __name__ == "__main__":
    unittest.main()
