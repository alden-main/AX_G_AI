"""R-F34·R-F35·R-N17: 일반 사용자 답변 서비스(검증 스트림, 프롬프트 입력, 서버 블록)."""

from __future__ import annotations

import shutil
import unittest

from ax_g_ai.errors import ClinicalChatProviderUnavailableError
from ax_g_ai.services.answer_verification import OMISSION_NOTE
from ax_g_ai.services.clinical_evidence import InMemoryEvidenceIndex
from ax_g_ai.services.consumer_health import HEALTH_CHAT_OPERATION, PRESCRIPTION_OPERATION, ConsumerHealthService
from ax_g_ai.services.prescription import analyze, extract_codes
from tests.services.test_clinical_chat import RecordingProvider
from tests.services.test_clinical_recommendation import RULES
from tests.services.test_dur_check import checker_from_snapshot, fixture_snapshot
from tests.services.test_prescription import OCR_TEXT
from tests.sse import collect


def evidence_index() -> InMemoryEvidenceIndex:
    return InMemoryEvidenceIndex.from_records(RULES["chunks.jsonl"], {}, include_unreviewed=True)


class HealthAnswerTest(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_carries_history_and_numbered_evidence_and_directives_are_dropped(self) -> None:
        provider = RecordingProvider(deltas=("물을 자주 드시고 쉬세요. ", "지금 먹는 약을 중단하세요. ", "증상이 계속되면 진료를 받아 보세요."))
        service = ConsumerHealthService(provider)
        chunk = evidence_index().chunk("335-C03-chunk")
        assert chunk is not None
        evidence = (chunk,)
        answer = await collect(service.stream_health_answer(
            question="목이 아파요", history=[{"role": "user", "text": "어제부터"}, {"role": "assistant", "text": "열이 있나요?"}],
            evidence=evidence,
        ))
        self.assertIn("물을 자주 드시고 쉬세요.", answer)
        self.assertNotIn("중단하세요", answer)
        self.assertTrue(answer.endswith(OMISSION_NOTE))
        request = provider.requests[0]
        self.assertEqual(request.operation, HEALTH_CHAT_OPERATION)
        self.assertTrue(request.prompt_version and request.prompt_version.startswith("consumer-"))
        self.assertIn("의사나 약사", request.instructions)
        self.assertIn("근거와 자료에 없는", request.instructions)  # 출처 표시 전용(기본)
        self.assertIn("사용자: 어제부터\n상담 도우미: 열이 있나요?", request.input)
        self.assertTrue(request.input.endswith("[질문]\n목이 아파요"))
        self.assertIn("[근거 1]", request.input)
        self.assertIn("UACR", request.input)

    async def test_general_knowledge_rule_follows_the_attribution_setting(self) -> None:
        provider = RecordingProvider(deltas=("충분히 쉬세요.",))
        await collect(ConsumerHealthService(provider, allow_general_knowledge=True).stream_health_answer(question="감기"))
        self.assertIn("일반 건강 정보", provider.requests[0].instructions)

    async def test_provider_failure_is_a_safe_error(self) -> None:
        with self.assertLogs("uvicorn.error", level="WARNING") as logs, self.assertRaises(ClinicalChatProviderUnavailableError):
            await collect(ConsumerHealthService(RecordingProvider(fail_after=0)).stream_health_answer(question="두통이 있어요"))
        self.assertTrue(any(f"ai_provider_failed operation={HEALTH_CHAT_OPERATION}" in line for line in logs.output))
        self.assertFalse(any("두통" in line for line in logs.output))


class PrescriptionExplanationTest(unittest.IsolatedAsyncioTestCase):
    async def test_provider_sees_the_analysis_only_and_server_blocks_end_the_answer(self) -> None:
        directory = fixture_snapshot()
        self.addCleanup(shutil.rmtree, directory.parent)
        analysis = analyze(extract_codes(OCR_TEXT), checker_from_snapshot(directory))
        provider = RecordingProvider(deltas=("클래리정은 세균 감염을 치료하는 약입니다. ", "궁금한 점은 약사에게 물어보세요."))
        answer = await collect(ConsumerHealthService(provider).stream_prescription_explanation(analysis=analysis))
        request = provider.requests[0]
        self.assertEqual(request.operation, PRESCRIPTION_OPERATION)
        for identifier in ("홍길동", "9001011234567", "900101-1234567", "01012345678", "999999999"):
            self.assertNotIn(identifier, request.input)
        self.assertIn("클래리정", request.input)
        self.assertIn('"확인하지 못한 약 코드 수": 1', request.input)
        body, _, blocks = answer.partition("\n\n[처방전 인식 결과]\n")
        self.assertIn("세균 감염을 치료하는 약입니다.", body)
        self.assertIn("• 약: 심바정 (simvastatin)", blocks)
        self.assertIn("[처방 점검 — 심평원 DUR 목록]", blocks)
        self.assertIn("병용금기", blocks)

    async def test_unusable_answer_still_shows_the_server_blocks(self) -> None:
        analysis = analyze(extract_codes("E119"), None)
        answer = await collect(ConsumerHealthService(RecordingProvider(deltas=('{"a": 1}',))).stream_prescription_explanation(
            analysis=analysis))
        self.assertTrue(answer.startswith("AI 답변 본문을 만들지 못했습니다."))
        self.assertIn("[처방전 인식 결과]\n• 상병 코드: E119 (이름 미확인)", answer)
        self.assertNotIn("[처방 점검", answer)


if __name__ == "__main__":
    unittest.main()
