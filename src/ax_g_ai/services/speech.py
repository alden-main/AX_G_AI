"""의료진 음성 질의 전사: 음성 입력 검사, STT 호출, 전사문 정리와 비식별화(D-37, D-38, D-42).

설계상 위치: 서비스 계층. 임상 API(``POST /internal/v1/transcriptions``)가 ``decode_audio``로 입력을 검사한 뒤
``SpeechTranscriber.transcribe``를 부른다. STT 엔진은 포트(``SpeechToTextClient``) 뒤에 있어 OpenAI와 로컬 Whisper가 같은
흐름을 탄다. 이 모듈은 EMR 변환기·환자 문맥 저장소·답변 생성 모듈을 import하지 않는다(R-N20).

역할: 전사문은 의사가 확인·수정하는 입력 초안이다. 코드는 확실한 것만 고친다 — 알려진 방송·자막 환각 문장과 반복 루프를
지우고(``clean_transcript``), 명시적인 식별정보를 한국어 자리표시자로 바꾼다(``redact_transcript``). 약품명·숫자·단위는
고치지 않는다. 비식별화 전 전사문은 이 프로세스 밖으로 내보내지 않으며, 음성·전사문은 로그에 쓰지 않는다(건수·시간만).
"""

from __future__ import annotations

import base64
import binascii
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Final

from ax_g_ai.errors import InvalidAudioError, SpeechNotRecognizedError, SttFailedError
from ax_g_ai.services.ports import AudioFormat, SpeechToTextClient

logger = logging.getLogger("uvicorn.error")

# ---------------------------------------------------------------------------------------------------------------------
# 입력 검사(D-37)
# ---------------------------------------------------------------------------------------------------------------------


def _is_mp3(audio: bytes) -> bool:
    return audio.startswith(b"ID3") or (len(audio) > 1 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0)


def _is_mp4(audio: bytes) -> bool:
    return audio[4:8] == b"ftyp"


_SIGNATURES: Final[dict[str, Callable[[bytes], bool]]] = {
    "webm": lambda audio: audio.startswith(b"\x1a\x45\xdf\xa3"),
    "ogg": lambda audio: audio.startswith(b"OggS"),
    "wav": lambda audio: audio.startswith(b"RIFF") and audio[8:12] == b"WAVE",
    "flac": lambda audio: audio.startswith(b"fLaC"),
    "mp3": _is_mp3,
    "m4a": _is_mp4,
    "mp4": _is_mp4,
}


def decode_audio(encoded: str, audio_format: AudioFormat, max_bytes: int) -> bytes:
    """base64 음성을 복호화하고 크기·형식 서명을 검사한다(``data:`` URL 접두사 허용).

    예외: ``InvalidAudioError`` — base64 오류, 크기 초과(복호화 전에 길이로 먼저 막는다), 선언한 형식과 다른 서명.
    """
    if encoded.startswith("data:"):
        encoded = encoded.partition(",")[2]
    # base64는 3바이트를 4글자로 쓴다. 상한을 넘는 입력은 복호화하지 않는다.
    if len(encoded) > math.ceil(max_bytes / 3) * 4 + 4:
        raise InvalidAudioError("audio_too_large")
    try:
        audio = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise InvalidAudioError("audio_not_base64") from error
    if not audio or len(audio) > max_bytes:
        raise InvalidAudioError("audio_size")
    if not _SIGNATURES[audio_format](audio):
        raise InvalidAudioError("audio_format_mismatch")
    return audio


# ---------------------------------------------------------------------------------------------------------------------
# 전사문 정리(D-38): 알려진 환각 문장과 반복 루프만 지운다.
# ---------------------------------------------------------------------------------------------------------------------

# 공백·문장부호를 지운 문장 **전체**와 비교한다(``fullmatch``). 흔한 단어를 앞뒤 ``.*``로 감싸지 않는다 — n-note의
# ``.*(구독|좋아요|알림설정).*(부탁|눌러).*``는 "혈압은 좋아요, 아스피린 용량 확인 부탁해요" 같은 임상 문장을 통째로 지웠다.
HALLUCINATION_PATTERNS: Final = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(끝까지)?시청해(주셔서|줘서)(정말)?(감사합니다|고맙습니다)",
    r"구독(과|하고)?좋아요(와|랑)?(알림설정)?(부탁드립니다|부탁드려요|눌러주세요)",
    r"(MBC|KBS|SBS|YTN|JTBC|MBN)뉴스[가-힣]{2,4}(입니다|기자입니다)",
    r"자막(제공|제작)(및광고)?[가-힣A-Za-z]*",
    r"다음(영상|시간)에?(서)?(또)?(만나요|뵙겠습니다)",
))
_SENTENCE_BOUNDARY = re.compile(r"((?<=[.!?。])\s+|\n+)")
_KEY_STRIP = re.compile(r"[\s.,!?·~\-\"'“”‘’。…]+")
# 같은 단어가 6번 이상 이어지면 디코딩 루프로 본다.
_WORD_LOOP = re.compile(r"(?<!\S)(\S+)(?:\s+\1(?!\S)){5,}")
# 같은 문장이 연달아 이 횟수 이상이면 디코딩 루프로 본다.
_SENTENCE_LOOP = 3


@dataclass(frozen=True)
class CleanedTranscript:
    """정리한 전사문과 지운 문장·루프 수."""

    text: str
    removed: int


def clean_transcript(text: str) -> CleanedTranscript:
    """알려진 환각 문장과 반복 루프만 지운다. 나머지 글자(약품명·숫자·단위)는 그대로 두고 원래 구분자로 다시 잇는다."""
    parts = _SENTENCE_BOUNDARY.split(text)
    pieces = [(parts[index], parts[index + 1] if index + 1 < len(parts) else "") for index in range(0, len(parts), 2)]
    removed = 0
    runs: list[list[tuple[str, str]]] = []
    last_key: str | None = None
    for sentence, separator in pieces:
        stripped = sentence.strip()
        key = _KEY_STRIP.sub("", stripped)
        if not key:
            continue
        if any(pattern.fullmatch(key) for pattern in HALLUCINATION_PATTERNS):
            removed += 1
            continue
        collapsed = _WORD_LOOP.sub(r"\1", stripped)
        removed += collapsed != stripped
        if key == last_key:
            runs[-1].append((collapsed, separator))
        else:
            runs.append([(collapsed, separator)])
        last_key = key
    kept: list[tuple[str, str]] = []
    for run in runs:
        if len(run) >= _SENTENCE_LOOP:
            removed += len(run) - 1
            run = [(run[0][0], run[-1][1])]
        kept.extend(run)
    joined = "".join(sentence + (separator if index < len(kept) - 1 else "") for index, (sentence, separator) in enumerate(kept))
    return CleanedTranscript(joined.strip(), removed)


# ---------------------------------------------------------------------------------------------------------------------
# 전사문 비식별화(D-42): 음성 경로만. 오탐을 줄이려고 이름표·호칭 같은 문맥이 있는 경우만 가린다.
# ---------------------------------------------------------------------------------------------------------------------

# 인구 비중이 높은 성씨만 둔다. 드문 성씨는 일반 단어와 겹쳐 오탐이 크다(n-note ``TranscriptRedactor``와 같은 목록).
_SURNAMES = "김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제탁국"
_NAME = rf"[{_SURNAMES}][가-힣]{{1,2}}"
_SPOKEN_DIGIT = "[공영일이삼사오육칠팔구]"
# 이름표 뒤 구분: 콜론·조사(구술에는 콜론이 없다: "성함은 홍길동이고").
_LABEL_TAIL = r"\s*(?:[:：#]|이요|은|는|이|가)?\s*"
# 성씨로 시작하지만 사람 이름이 아닌 호칭·직함·일반어다. 값 전체 또는 첫 글자를 뺀 나머지가 여기 있으면 가리지 않는다
# ("선생님", "김선생님", "박사님", "전공의님", "마음씨").
_TITLES: Final = frozenset({
    "선생", "선배", "주치의", "교수", "원장", "과장", "부장", "실장", "팀장", "주임", "대리", "반장", "회장", "사장", "박사",
    "전공의", "전문의", "인턴", "조교", "강사", "이사", "전무", "차장", "국장", "소장", "조장", "선임", "연구원", "공무원",
    "주무관", "고객", "기사", "여사", "도우미", "이모", "고모", "이모부", "고모부", "조무사", "수간호", "보호", "환자", "간병",
    "장모", "장인", "사모", "부모", "조카", "아드", "도련", "형", "누", "동생", "주인", "마음", "하느", "임금", "제수",
})
_PLAIN_RULES: Final = (
    ("주민등록번호", re.compile(r"(?<!\d)\d{6}-?[1-4]\d{6}(?!\d)")),
    ("이메일", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("전화번호", re.compile(r"(?<!\d)(?:01[016789]|0\d{1,2})[- ]?\d{3,4}[- ]?\d{4}(?!\d)")),
    # 한글로 읽은 번호: "공일공 일이삼사 오육칠팔".
    ("전화번호", re.compile(rf"(?<![가-힣])공\s?일\s?[공영일육칠팔구](?:[\s-]?{_SPOKEN_DIGIT}){{7,8}}")),
)
# 이름표는 남기고 값만 바꾼다. 단독 "이름"은 이름표로 쓰지 않는다("성분 이름은 심바스타틴" — 성씨 '심'으로 시작하는 약품명).
_LABELED_RULES: Final = (
    ("등록번호", re.compile(
        rf"(?P<label>(?:환자\s?번호|등록\s?번호|병록\s?번호|차트\s?번호|MRN){_LABEL_TAIL})(?P<value>[A-Za-z0-9][A-Za-z0-9-]{{3,}})", re.IGNORECASE)),
    ("생년월일", re.compile(
        rf"(?P<label>생년월일{_LABEL_TAIL})"
        r"(?P<value>\d{2,4}\s?[./-]\s?\d{1,2}\s?[./-]\s?\d{1,2}|\d{2,4}\s?년\s?\d{1,2}\s?월\s?\d{1,2}\s?일|\d{6,8})")),
    ("이름", re.compile(rf"(?P<label>(?:성함|성명|환자\s?이름|환자명|보호자\s?이름|보호자명){_LABEL_TAIL})(?P<value>{_NAME})")),
)
_HONORIFIC = re.compile(rf"(?<![가-힣])(?P<value>{_NAME})(?P<suffix>\s?(?:님|씨))")


@dataclass(frozen=True)
class RedactedTranscript:
    """비식별화한 전사문과 바꾼 식별정보 수."""

    text: str
    count: int


def redact_transcript(text: str) -> RedactedTranscript:
    """명시적인 식별정보를 ``[주민등록번호]``·``[전화번호]``·``[이메일]``·``[등록번호]``·``[생년월일]``·``[이름]``으로 바꾼다.

    규칙 기반이라 문맥 없이 말한 이름("철수가 열이 나요")은 가리지 못한다. 의사가 전사문을 확인하는 단계가 마지막 방어선이다.
    """
    count = 0

    def placeholder(kind: str) -> Callable[[re.Match[str]], str]:
        def replace(_match: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return f"[{kind}]"
        return replace

    def labeled(kind: str) -> Callable[[re.Match[str]], str]:
        def replace(match: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return f"{match.group('label')}[{kind}]"
        return replace

    def honorific(match: re.Match[str]) -> str:
        nonlocal count
        value = match.group("value")
        if value in _TITLES or value[1:] in _TITLES:
            return match.group(0)
        count += 1
        return f"[이름]{match.group('suffix')}"

    redacted = text
    for kind, pattern in _PLAIN_RULES:
        redacted = pattern.sub(placeholder(kind), redacted)
    for kind, pattern in _LABELED_RULES:
        redacted = pattern.sub(labeled(kind), redacted)
    redacted = _HONORIFIC.sub(honorific, redacted)
    return RedactedTranscript(redacted, count)


# ---------------------------------------------------------------------------------------------------------------------
# 사용 사례
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TranscriptionResult:
    """전사 API 응답 내용. ``text``는 정리·비식별화를 마친 전사문이다."""

    text: str
    language: str | None
    provider: str
    model: str
    removed_segments: int
    redaction_count: int


class SpeechTranscriber:
    """STT 호출 → 정리 → 비식별화를 묶는다. ``runtime``이 STT가 켜져 있을 때만 만든다."""

    def __init__(self, client: SpeechToTextClient, *, prompt: str | None, prompt_version: str, max_audio_bytes: int) -> None:
        """입력:
            client: STT 포트 구현(OpenAI 또는 로컬 Whisper).
            prompt: STT 문맥 힌트(D-39). ``None``이면 보내지 않는다.
            prompt_version: 로그에 남길 힌트 버전.
            max_audio_bytes: 음성 최대 크기(``decode_audio`` 상한).
        """
        self.client = client
        self.prompt = prompt
        self.prompt_version = prompt_version
        self.max_audio_bytes = max_audio_bytes

    async def transcribe(self, audio: bytes, audio_format: AudioFormat, language: str | None) -> TranscriptionResult:
        """음성을 비식별화한 전사문으로 바꾼다.

        예외: ``SttFailedError``(엔진 실패·비식별화 실패 — 덜 가린 텍스트를 내보내지 않는다), ``SpeechNotRecognizedError``(정리 후 빈 전사문).
        """
        client = self.client
        started_at = perf_counter()
        try:
            spoken = await client.transcribe(audio, audio_format, language=language, prompt=self.prompt)
        except SttFailedError as error:
            logger.warning("stt_failed provider=%s model=%s reason=%s", client.provider, client.model, error)
            raise
        cleaned = clean_transcript(spoken.text)
        if not cleaned.text:
            logger.info("stt_no_speech provider=%s model=%s audio_bytes=%d removed_segments=%d",
                        client.provider, client.model, len(audio), cleaned.removed)
            raise SpeechNotRecognizedError("speech_not_recognized")
        try:
            redacted = redact_transcript(cleaned.text)
        except Exception as error:  # 규칙 오류로 덜 가린 전사문이 나가지 않게 실패로 바꾼다(유형만 기록).
            logger.warning("stt_failed provider=%s model=%s reason=stt_redaction_failed error_type=%s",
                           client.provider, client.model, type(error).__name__)
            raise SttFailedError("stt_redaction_failed") from error
        logger.info(
            "stt_usage provider=%s model=%s prompt_version=%s audio_bytes=%d duration_ms=%d chars=%d removed_segments=%d redactions=%d",
            client.provider, client.model, self.prompt_version, len(audio), (perf_counter() - started_at) * 1000,
            len(redacted.text), cleaned.removed, redacted.count,
        )
        return TranscriptionResult(redacted.text, spoken.language, client.provider, client.model, cleaned.removed, redacted.count)
