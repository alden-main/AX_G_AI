"""일반 사용자 건강 질의응답·처방전 설명 서비스(``consumer`` 프로필, D-28).

설계상 위치: 서비스 계층. ``consumer_api``가 요청마다 근거를 찾고(``find_evidence``) 답변 스트림을 받는다. 임상 채팅과 같은 검증 스트림
(``answer_stream.VerifiedStream``)을 쓰고, 임상 채팅·EMR·환자 문맥 모듈은 import하지 않는다(R-N18).

역할: 질문·이력·근거(또는 처방전 분석 결과·근거)로 Provider 요청을 만들고, 앞부분 점검·문장 검증을 통과한 문장만 내보낸다. 처방전 설명
끝에는 서버가 만든 인식 결과 블록과 DUR 점검 블록을 붙인다. Provider 실패는 ``ClinicalChatProviderUnavailableError``로 바뀐다.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence

from ax_g_ai.prompts.consumer import (
    PRESCRIPTION_REQUEST,
    PROMPT_VERSION,
    compose_health_chat_input,
    compose_prescription_input,
    health_chat_instructions,
    prescription_instructions,
)
from ax_g_ai.services.answer_review import dur_notice
from ax_g_ai.services.answer_stream import VerifiedStream, provider_failure
from ax_g_ai.services.answer_verification import build_facts
from ax_g_ai.services.clinical_evidence import EvidenceChunk, EvidenceRetriever, evidence_payload, search_evidence
from ax_g_ai.services.drug_info import DrugInfo
from ax_g_ai.services.ports import OpenAIRequest, ProviderClient, ReferenceLookup
from ax_g_ai.services.prescription import PrescriptionAnalysis, dur_assessment, prescription_notice

HEALTH_CHAT_OPERATION = "consumer_health_chat_stream"
PRESCRIPTION_OPERATION = "consumer_prescription_explanation_stream"


class ConsumerHealthService:
    """일반 사용자 답변을 만든다(생성 후 상태를 바꾸지 않는다)."""

    def __init__(
        self, provider: ProviderClient, reference_lookup: ReferenceLookup | None = None, *,
        evidence_limit: int = 3, allow_general_knowledge: bool = False, drug_info: DrugInfo | None = None,
    ) -> None:
        """서비스를 만든다.

        입력:
            provider: Provider 호출 클라이언트.
            reference_lookup: 출처 미확인 참조 DB(출처 표시 전용이면 ``None``). 처방전 분석(``analyze``)이 쓴다.
            evidence_limit: 답변 하나에 인용할 근거 문단 최대 개수.
            allow_general_knowledge: 근거 밖의 일반 건강 정보를 허용할지(``AX_G_ATTRIBUTED_SOURCES_ONLY``의 반대).
            drug_info: 출처 있는 공개 약·상병 정보(D-34). 처방전 분석이 쓴다. 없으면 이름·성분만.
        """
        self._verified = VerifiedStream(provider)
        self.reference_lookup = reference_lookup
        self.drug_info = drug_info
        self._evidence_limit = evidence_limit
        self._allow_general_knowledge = allow_general_knowledge

    def find_evidence(self, query: str, retriever: EvidenceRetriever | None) -> tuple[EvidenceChunk, ...]:
        """``query``에 인용할 근거(임상과 같은 인용 게이트·검색기). 검색 실패는 빈 결과."""
        return search_evidence(retriever, query, self._evidence_limit) if query.strip() else ()

    async def stream_health_answer(
        self, *, question: str, history: Sequence[Mapping[str, str]] = (), evidence: Sequence[EvidenceChunk] = (),
    ) -> AsyncIterator[str]:
        """건강 질문 답변을 검증된 문장 단위로 내보낸다(이력은 저장하지 않는다)."""
        numbered = evidence_payload(evidence)
        request = self._request(
            HEALTH_CHAT_OPERATION, health_chat_instructions(allow_general_knowledge=self._allow_general_knowledge),
            compose_health_chat_input(question, history, numbered),
        )
        facts = build_facts({}, question, list(history), numbered)
        with provider_failure(request.operation):
            async for sentence in self._verified.stream(request, question, facts):
                yield sentence

    async def stream_prescription_explanation(
        self, *, analysis: PrescriptionAnalysis, evidence: Sequence[EvidenceChunk] = (),
    ) -> AsyncIterator[str]:
        """처방전 설명을 내보내고 끝에 인식 결과 블록과 DUR 점검 블록(있을 때)을 붙인다."""
        numbered = evidence_payload(evidence)
        payload = analysis.payload()
        request = self._request(
            PRESCRIPTION_OPERATION, prescription_instructions(allow_general_knowledge=self._allow_general_knowledge),
            compose_prescription_input(payload, numbered),
        )
        notice = dur_notice(dur_assessment(analysis), prescribed=bool(analysis.medicines))
        facts = build_facts({}, payload, numbered)
        with provider_failure(request.operation):
            async for sentence in self._verified.stream(request, PRESCRIPTION_REQUEST, facts, has_notice=True):
                yield sentence
        yield prescription_notice(analysis)
        if notice:
            yield notice

    def _request(self, operation: str, instructions: str, input: str) -> OpenAIRequest:
        """작업 이름과 프롬프트 판을 붙인 Provider 요청(둘 다 추적에 남으며 사용자 데이터는 없다)."""
        return OpenAIRequest(instructions, input, operation=operation, prompt_version=f"consumer-{PROMPT_VERSION}")
