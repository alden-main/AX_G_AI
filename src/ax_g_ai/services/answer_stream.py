"""Provider 답변 스트림의 공용 안전 장치: 앞부분 점검 → 문장 검증 → 고정 안내, 그리고 Provider 실패 분류.

설계상 위치: 서비스 계층(D-32). 임상 채팅(``ClinicalChatService``)과 일반 사용자 답변(``ConsumerHealthService``)이 같은 검증을
거치도록 Provider만 받는 ``VerifiedStream``으로 모았다. 그래서 일반 사용자 서비스는 임상 채팅 모듈을 import하지 않는다(R-N18).

역할: ``stream``은 Provider 스트림 앞부분을 점검(질문 되풀이·JSON이면 한 번 다시 요청)한 뒤, 문장 단위로 이 요청의 자료와
대조해 통과한 문장만 내보낸다(``answer_verification``). ``provider_failure``는 Provider 실패를 분류해 로그로 남기고
``ClinicalChatProviderUnavailableError``로 바꾼다. 로그에는 답변·프롬프트 본문을 남기지 않는다.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import contextmanager

from ax_g_ai.errors import ClinicalChatProviderUnavailableError
from ax_g_ai.services.answer_review import check_opening, fallback_answer
from ax_g_ai.services.answer_verification import OMISSION_NOTE, Facts, SentenceSplitter, check_sentence
from ax_g_ai.services.ports import OpenAIProviderError, OpenAIRequest, ProviderClient

logger = logging.getLogger("uvicorn.error")


class VerifiedStream:
    """Provider 하나로 검증된 답변 스트림을 만든다(생성 후 상태를 바꾸지 않는다)."""

    def __init__(self, provider: ProviderClient) -> None:
        self._provider = provider

    async def stream(
        self, request: OpenAIRequest, question: str, facts: Facts, *, has_notice: bool = False, fallback: bool = True,
    ) -> AsyncIterator[str]:
        """``checked`` 스트림을 문장 단위로 검증해 통과한 문장만 내보낸다(``answer_verification``).

        역할: 문장이 완성될 때마다 이 요청의 자료(``facts``)와 대조한다. 아직 아무것도 내보내지 않았을 때 걸리면 한 번 다시
            요청하고, 내보내기 시작한 뒤(또는 다시 받은 답변에서) 걸리면 그 문장을 빼고 답변 끝에 생략 안내(``OMISSION_NOTE``)를
            붙인다. 통과한 문장이 하나도 없으면 고정 안내 문장(``fallback``이 참일 때)을 보낸다. 끝나면 문장·제거·재요청 건수와
            위반 종류만 로그로 남긴다(본문은 남기지 않음).
        입력:
            request: Provider 요청.
            question: 질문 되풀이 비교에 쓸 질문.
            facts: 검증 기준(``build_facts``).
            has_notice: 답변 끝에 서버 블록(DUR 점검 등)이 붙는지(안내 문장을 고른다).
            fallback: False면 통과한 문장이 없을 때 아무것도 내보내지 않는다(덧붙이는 해설용).
        출력: 검증한 문장(조각) 비동기 반복자.
        """
        dropped: Counter[str] = Counter()  # 위반 종류별 건수(다시 요청한 첫 문장 포함, 로그용)
        sent, omitted, regenerated = 0, 0, False
        for attempt in (1, 2):
            splitter, restart = SentenceSplitter(), False
            deltas = self.checked(request, question, has_notice=has_notice, fallback=fallback)
            try:
                async for delta in deltas:
                    for sentence in splitter.feed(delta):
                        if (problem := check_sentence(sentence, facts)) is None:
                            sent += bool(sentence.strip())  # 빈 줄은 '이미 보낸 문장'으로 세지 않는다(첫 문장 재요청 판단)
                            yield sentence
                        elif sent == 0 and attempt == 1:
                            restart = True
                            dropped[problem] += 1
                            break
                        else:
                            dropped[problem] += 1
                            omitted += 1
                    if restart:
                        break
                else:
                    for sentence in splitter.flush():
                        if (problem := check_sentence(sentence, facts)) is None:
                            sent += bool(sentence.strip())
                            yield sentence
                        else:
                            dropped[problem] += 1
                            omitted += 1
            finally:
                if isinstance(deltas, AsyncGenerator):  # 버린 스트림의 연결을 닫는다
                    await deltas.aclose()
            if not restart:
                break
            regenerated = True
            log_rejected(request.operation, "unverified_opening", attempt)
        if sent == 0 and fallback:
            yield fallback_answer(has_notice=has_notice)
        elif omitted and sent:
            yield "\n\n" + OMISSION_NOTE
        logger.info(
            "answer_verified operation=%s sentences=%d dropped=%d regenerated=%s problems=%s",
            request.operation, sent, sum(dropped.values()), regenerated, ",".join(sorted(dropped)) or "-",
        )

    async def checked(
        self, request: OpenAIRequest, question: str, *, has_notice: bool = False, fallback: bool = True,
    ) -> AsyncIterator[str]:
        """Provider 스트림 앞부분을 점검해 질문 되풀이를 잘라 내고, 쓸 수 없으면 한 번 다시 요청한다.

        역할: 앞부분이 질문과 갈라질 때까지만 모아 두고(되풀이가 아니면 첫 조각을 바로 내보낸다), 아직 아무것도 내보내지
            않았을 때만 다시 요청한다. 내보내기 시작한 뒤의 내용(내부 키 등)은 고칠 수 없다. 두 번 모두 쓸 수 없으면
            오류 대신 고정 안내 문장(``fallback_answer``)을 한 조각으로 내보낸다.
        입력:
            request: Provider 요청.
            question: 되풀이 비교에 쓸 질문.
            has_notice: 답변 끝에 서버 블록이 붙는지(안내 문장을 고른다).
            fallback: False면 두 번 모두 쓸 수 없을 때 안내 문장 없이 아무것도 내보내지 않는다(덧붙이는 해설용).
        출력: 텍스트 조각 비동기 반복자.
        """
        problem = None
        for attempt in (1, 2):
            buffer, started = "", False
            deltas = self._provider.stream(request)
            try:
                async for delta in deltas:
                    if started:
                        yield delta
                        continue
                    buffer += delta
                    opening = check_opening(buffer, question)
                    if opening.state == "bad":
                        break
                    if opening.state == "ok":
                        started = True
                        yield opening.text
                else:
                    if not started:
                        opening = check_opening(buffer, question, final=True)
                        if opening.state == "ok":
                            started = True
                            yield opening.text
            finally:
                if isinstance(deltas, AsyncGenerator):  # 버린 스트림의 연결을 닫는다
                    await deltas.aclose()
            if started:
                return
            problem = opening.problem
            log_rejected(request.operation, problem, attempt)
        if fallback:
            log_fallback(request.operation, problem)
            yield fallback_answer(has_notice=has_notice)


def log_rejected(operation: str, problem: object, attempt: int) -> None:
    """점검에서 걸린 답변을 기록한다(답변 본문·프롬프트는 남기지 않는다)."""
    logger.warning("provider_answer_rejected operation=%s reason=%s attempt=%d", operation, problem, attempt)


def log_fallback(operation: str, problem: object) -> None:
    """두 번 모두 쓸 수 없어 안내 문장으로 답한 요청을 기록한다(API 응답은 200이므로 이 로그로 집계한다)."""
    logger.warning("provider_answer_fallback operation=%s reason=%s", operation, problem)


@contextmanager
def provider_failure(operation: str) -> Iterator[None]:
    """감싼 블록의 Provider 실패를 분류해 로그로 남기고 서비스 오류로 바꾼다.

    역할: 프롬프트·EMR·API Key 없이 작업 이름, 오류 타입, 사유(``OpenAIProviderError``면 그 메시지, 아니면
        ``unexpected_provider_exception``)만 기록한다.
    입력:
        operation: 로그와 오류 메시지에 쓸 작업 이름.
    출력: 없음(컨텍스트 매니저로 한 번 ``yield``).
    예외: 블록에서 어떤 예외가 나도 ``ClinicalChatProviderUnavailableError``로 바꿔 던진다.
    """
    try:
        yield
    except Exception as error:
        reason = str(error) if isinstance(error, OpenAIProviderError) else "unexpected_provider_exception"
        logger.warning(
            "ai_provider_failed operation=%s error_type=%s reason=%s",
            operation,
            type(error).__name__,
            reason,
        )
        raise ClinicalChatProviderUnavailableError(f"{operation} is unavailable") from error
