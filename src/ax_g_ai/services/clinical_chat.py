"""준비된 비식별 EMR 문맥으로 Provider를 호출하는 의료진 챗봇 서비스.

설계상 위치: 서비스 계층의 Provider 호출 지점. API 라우트와 ``clinical_grounding``이 채팅 답변·스트리밍·환자 요약·
추천·메모 소견 추출에 이 서비스를 쓰고, 이 서비스는 ``prompts.clinical``로 입력을 조립해 ``ProviderClient``를 부른다.

역할: 요청 종류별 Provider 요청(``OpenAIRequest``)을 만들고, 말뭉치 스냅샷의 검색기로 인용 근거를 찾으며,
Provider 실패를 분류해 로그로 남긴 뒤 ``ClinicalChatProviderUnavailableError``로 바꾼다.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from ax_g_ai.errors import ClinicalChatProviderUnavailableError
from ax_g_ai.prompts.clinical import (
    DUR_COMMENTARY_REQUEST,
    FINDING_EXTRACTION_INSTRUCTIONS,
    ONE_SHOT_PATIENT_SUMMARY_REQUEST,
    PROMPT_VERSION,
    RECOMMENDATION_REQUEST,
    ModelProfile,
    compose_finding_extraction,
    compose_prepared_snapshot_question,
    compose_recommendation_input,
    finding_extraction_output,
    prompt_texts,
)
from ax_g_ai.prompts.data_labels import PromptLabels
from ax_g_ai.services.answer_review import DUR_ONLY_ANSWER, dur_notice, record_notice
from ax_g_ai.services.answer_stream import VerifiedStream
from ax_g_ai.services.answer_stream import provider_failure as _provider_failure
from ax_g_ai.services.answer_verification import Facts, build_facts
from ax_g_ai.services.clinical_evidence import EvidenceChunk, EvidenceRetriever, evidence_payload, search_evidence
from ax_g_ai.services.clinical_recommendation import prompt_view
from ax_g_ai.services.ports import OpenAIRequest, ProviderClient, ProviderOutputError, ReferenceLookup
from ax_g_ai.services.question_facts import asks_only_for_dur

logger = logging.getLogger("uvicorn.error")
__all__ = ["ClinicalChatService", "evidence_payload"]


class ClinicalChatService:
    """Provider 호출과 실패 분류를 담당한다.

    역할: 채팅·요약·추천·소견 추출 요청을 조립해 Provider에 보내고 결과(문자열, 스트림, 구조화 모델)를 돌려준다.

    ``snapshot``은 ``RawEmrPayloadMapper``가 비식별 처리한 문맥이어야 한다. Provider
    실패는 원인과 무관하게 ``ClinicalChatProviderUnavailableError``로 바뀌고, 로그에는
    프롬프트·EMR·API Key 없이 분류된 사유만 남는다.

    근거 검색기는 갖지 않는다. 근거는 요청의 말뭉치 스냅샷(``CorpusSnapshot.evidence``)에서 찾아
    (``find_evidence``) 답변 메서드에 넘기므로, 한 요청의 근거·규칙·DUR이 같은 릴리스에서 온다.
    """

    def __init__(
        self,
        provider: ProviderClient,
        reference_lookup: ReferenceLookup | None = None,
        *, evidence_limit: int = 3, allow_general_knowledge: bool = False, prompt_labels: PromptLabels = "korean",
        model_profile: ModelProfile = "compact",
    ) -> None:
        """서비스를 만든다.

        역할: Provider, 참조 DB 조회기, 근거 개수 한도, 일반 지식 허용 여부를 보관한다.
        입력:
            provider: Provider 호출 클라이언트.
            reference_lookup: 질문으로 로컬 참조 DB를 찾는 조회기. ``None``이면 참조를 싣지 않는다.
            evidence_limit: 질문 하나에 인용할 근거 문단 최대 개수.
            allow_general_knowledge: 추천 답변에 말뭉치 출처 없는 일반 지식 제안을 허용할지 여부.
            prompt_labels: 프롬프트 데이터·규칙 문구의 항목 이름 표기 방식(``korean`` 기본, ``english``는 비교 실험용).
            model_profile: 모델 프로필. ``compact``면 DUR만 묻는 질문을 모델 없이 답하고, ``capable``이면 모델이 답한다.
        출력: 없음.
        """
        self._provider = provider
        self._verified = VerifiedStream(provider)
        # False(출처 표기 전용): 추천은 말뭉치 출처 없는 제안을 덧붙일 수 없다.
        self._allow_general_knowledge = allow_general_knowledge
        self._reference_lookup = reference_lookup
        self._evidence_limit = evidence_limit
        self._labels = prompt_labels
        self._profile = model_profile

    @property
    def answers_dur_only_itself(self) -> bool:
        """DUR만 묻는 질문을 서버의 DUR 점검 블록으로 먼저 답하는지(두 프로필 모두). 그러면 근거 검색이 필요 없다.

        ``compact``는 블록으로 끝내고, ``capable``은 블록 뒤에 짧은 해설(``_dur_commentary``)을 잇는다. 모델이 DUR을 처음부터
        풀어 쓰면 첫 글자까지 25초 안팎이 걸렸다(30B, 사고 포함).
        """
        return True

    def find_evidence(self, question: str, retriever: EvidenceRetriever | None) -> tuple[EvidenceChunk, ...]:
        """``question``에 인용할 근거를 ``retriever``(요청의 말뭉치 스냅샷)에서 찾는다.

        역할: ``evidence_limit``개까지 검색하고, 검색 실패는 경고 로그만 남기고 빈 결과로 넘긴다(근거는 선택 사항).
            로그에는 문단 id와 미검수 개수만 남긴다.
        입력:
            question: 검색할 질문 텍스트.
            retriever: 스냅샷의 근거 검색기. ``None``이면 검색하지 않는다.
        출력: 인용할 ``EvidenceChunk`` 튜플(없으면 빈 튜플).
        """
        return search_evidence(retriever, question, self._evidence_limit)

    async def stream_prepared_snapshot(
        self, *, question: str, snapshot: Mapping[str, Any], reference_record: str | None = None,
        evidence: Sequence[EvidenceChunk] = (), assessment: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """준비된 EMR 문맥 답변을 Provider 텍스트가 도착하는 대로 조각 단위로 내보낸다(DUR 경고 문장은 마지막 조각)."""
        notice = dur_notice(assessment, prescribed=bool(snapshot.get("prescriptions")))
        if self.answers_dur_only_itself and (answer := _server_answer("prepared_snapshot_chat_stream", question, notice)) is not None:
            yield answer
            if self._profile == "capable":
                async for delta in self._dur_commentary(snapshot, assessment):
                    yield delta
            return
        request = self._chat_request("prepared_snapshot_chat_stream", question, snapshot, reference_record, evidence, assessment)
        facts = build_facts(snapshot, assessment, evidence_payload(evidence), question, reference_record)
        with _provider_failure(request.operation):
            async for delta in self._stream_verified(request, question, facts, has_notice=notice is not None):
                yield delta
        if notice:
            yield notice

    async def extract_findings(self, *, note: str, vocabulary: Sequence[str]) -> dict[str, bool]:
        """의료진 메모를 규칙 소견 키로 옮긴다(명시됨 → True, 부정됨 → False).

        역할: 어휘로 제한한 구조화 출력으로 Provider에 소견 추출을 요청한다. 형식이 깨지거나 잘린 Provider 답변은
            요청을 실패시키지 않고 소견 없음으로 처리한다. 호출자가 ``findings_used``를 돌려주므로 의료진은 무엇이
            적용되었는지 볼 수 있다. 같은 키가 명시와 부정 양쪽에 있으면 부정으로 본다.
        입력:
            note: 의료진 메모. 공백뿐이면 호출하지 않는다.
            vocabulary: 허용할 규칙 소견 키 목록. 비어 있으면 호출하지 않는다.
        출력: 소견 키 → True/False 딕셔너리(없으면 빈 딕셔너리).
        예외: Provider 호출 실패 시 ``ClinicalChatProviderUnavailableError``.
        """
        if not note.strip() or not vocabulary:
            return {}
        request = self._request(
            "finding_extraction", compose_finding_extraction(note, list(vocabulary)), instructions=FINDING_EXTRACTION_INSTRUCTIONS,
        )
        with _provider_failure(request.operation):
            try:
                extracted = await self._provider.respond_structured(request, finding_extraction_output(tuple(vocabulary)))
            except ProviderOutputError as error:
                logger.warning("finding_extraction_invalid reason=%s", error)
                return {}
        # 명시와 부정이 함께 있는 키는 부정으로 센다.
        return {**dict.fromkeys(extracted.present, True), **dict.fromkeys(extracted.absent, False)}

    async def stream_recommendation(
        self, *, snapshot: Mapping[str, Any], assessment: Mapping[str, Any], evidence: Sequence[EvidenceChunk],
        clinical_note: str | None = None, question: str | None = None,
    ) -> AsyncIterator[str]:
        """추천 답변을 Provider 텍스트가 도착하는 대로 조각 단위로 내보낸다."""
        notice = dur_notice(assessment, prescribed=bool(snapshot.get("prescriptions")))
        request = self._recommendation_request("clinical_recommendation_stream", snapshot, assessment, evidence, clinical_note, question)
        facts = build_facts(snapshot, assessment, evidence_payload(evidence), clinical_note, question)
        with _provider_failure(request.operation):
            async for delta in self._stream_verified(
                request, question or RECOMMENDATION_REQUEST, facts, has_notice=notice is not None,
            ):
                yield delta
        if notice:
            yield notice

    def _recommendation_request(
        self, operation: str, snapshot: Mapping[str, Any], assessment: Mapping[str, Any], evidence: Sequence[EvidenceChunk],
        clinical_note: str | None, question: str | None,
    ) -> OpenAIRequest:
        """추천 요청을 만든다(질문이 없으면 ``RECOMMENDATION_REQUEST``)."""
        return self._request(operation, compose_recommendation_input(
            snapshot, prompt_view(assessment), evidence_payload(evidence), clinical_note=clinical_note,
            question=question or RECOMMENDATION_REQUEST, allow_general_knowledge=self._allow_general_knowledge, labels=self._labels,
            profile=self._profile,
        ))

    async def stream_summary_once(self, *, snapshot: Mapping[str, Any]) -> AsyncIterator[str]:
        """일회성 EMR 요약을 Provider 텍스트가 도착하는 대로 조각 단위로 내보낸다.

        JSON 스키마가 없으므로 전체 요약이 생성되기 전에 첫 문장을 보여 줄 수 있다(환자 문맥 준비 스트림도 이 요약을 쓴다).
        기록된 진단·처방은 끝에 코드가 만든 기록 블록(``record_notice``)으로 붙인다.
        """
        request = self._summary_request("one_shot_patient_summary_stream", snapshot)
        with _provider_failure(request.operation):
            async for delta in self._stream_verified(request, ONE_SHOT_PATIENT_SUMMARY_REQUEST, build_facts(snapshot)):
                yield delta
        if notice := record_notice(snapshot):
            yield notice

    async def _dur_commentary(self, snapshot: Mapping[str, Any], assessment: Mapping[str, Any] | None) -> AsyncIterator[str]:
        """DUR 점검 블록 뒤에 붙이는 짧은 해설(``capable``). 블록은 이미 보냈으므로 해설이 실패하면 경고 로그만 남기고 끝낸다.

        역할: 경고의 임상적 의미와 근거를 붙인 검토 선택지를 몇 문장으로 요청한다(``DUR_COMMENTARY_REQUEST``). 자체 모델
            배포에서는 이 작업(``dur_commentary_stream``)의 사고를 꺼서(``AI_NO_THINKING_OPERATIONS``) 빨리 끝낸다.
        """
        request = self._chat_request("dur_commentary_stream", DUR_COMMENTARY_REQUEST, snapshot, None, (), assessment)
        started = False
        try:
            with _provider_failure(request.operation):
                async for delta in self._stream_verified(
                    request, DUR_COMMENTARY_REQUEST, build_facts(snapshot, assessment), fallback=False,
                ):
                    if not started:
                        started = True
                        yield "\n\n[처방 점검 해설]\n"
                    yield delta
        except ClinicalChatProviderUnavailableError:
            logger.warning("dur_commentary_skipped operation=%s started=%s", request.operation, started)

    def _stream_verified(
        self, request: OpenAIRequest, question: str, facts: Facts, *, has_notice: bool = False, fallback: bool = True,
    ) -> AsyncIterator[str]:
        """앞부분 점검과 문장 검증을 거친 답변 스트림(공용 ``answer_stream.VerifiedStream.stream``, D-32)."""
        return self._verified.stream(request, question, facts, has_notice=has_notice, fallback=fallback)

    def _stream_checked(
        self, request: OpenAIRequest, question: str, *, has_notice: bool = False, fallback: bool = True,
    ) -> AsyncIterator[str]:
        """앞부분 점검만 거친 답변 스트림(공용 ``answer_stream.VerifiedStream.checked``, D-32)."""
        return self._verified.checked(request, question, has_notice=has_notice, fallback=fallback)

    def _chat_request(
        self, operation: str, question: str, snapshot: Mapping[str, Any], reference_record: str | None,
        evidence: Sequence[EvidenceChunk], assessment: Mapping[str, Any] | None = None,
    ) -> OpenAIRequest:
        """채팅 답변용 Provider 요청을 만든다.

        역할: 조회기가 있으면 질문으로 로컬 참조 DB를 찾아 함께 싣고, 근거는 번호를 붙이고 규칙 평가 결과는
            프롬프트용 형태(``prompt_view``)로 바꿔 ``compose_prepared_snapshot_question``에 넘긴다.
        입력:
            operation: trace·로그에 남길 작업 이름.
            question: 의료진 질문.
            snapshot: 비식별 EMR 문맥.
            reference_record: 참고 기록 텍스트(없으면 ``None``).
            evidence: 인용할 근거 문단.
            assessment: 규칙 평가 결과(없으면 ``None``, 싣지 않음).
        출력: ``OpenAIRequest``.
        """
        references =self._reference_lookup.search_question(question) if self._reference_lookup else None
        return self._request(operation, compose_prepared_snapshot_question(
            question, snapshot, reference_record, references, evidence=evidence_payload(evidence),
            assessment=prompt_view(assessment) if assessment else None, labels=self._labels, profile=self._profile,
        ))

    def _request(self, operation: str, input: str, *, instructions: str | None = None) -> OpenAIRequest:
        """작업 이름과 프롬프트 버전을 붙인 Provider 요청(둘 다 trace에 남으며 환자 데이터는 없다).

        역할: 지시문 기본값은 표기 방식에 맞춘 임상 지시문이다. 영문 키 표기면 프롬프트 버전에 ``-en``을, ``capable`` 프로필이면
            ``-capable``을 붙여 추적에서 구분한다.
        """
        version = PROMPT_VERSION + ("-en" if self._labels == "english" else "") + ("-capable" if self._profile == "capable" else "")
        return OpenAIRequest(
            prompt_texts(self._labels, self._profile).instructions if instructions is None else instructions, input,
            operation=operation, prompt_version=version,
        )

    def _summary_request(self, operation: str, snapshot: Mapping[str, Any]) -> OpenAIRequest:
        """일회성 환자 요약 요청을 만든다."""
        return self._request(operation, compose_prepared_snapshot_question(
            ONE_SHOT_PATIENT_SUMMARY_REQUEST, snapshot, one_shot_summary=True, labels=self._labels,
        ))


def _server_answer(operation: str, question: str, notice: str | None) -> str | None:
    """DUR 점검만 묻는 질문이고 DUR 점검 블록이 있으면 모델 없이 만든 답변을, 아니면 ``None``을 돌려준다.

    역할: 작은 자체 모델이 이 질문에 DUR 결론을 뒤집거나 프롬프트 JSON을 그대로 내는 일이 있어, 결정적으로 답한다.
    """
    if notice is None or not asks_only_for_dur(question):
        return None
    logger.info("server_answer operation=%s kind=dur_only", operation)
    return DUR_ONLY_ANSWER + notice
