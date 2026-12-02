"""R-F42·R-F43·R-F44·R-F46: 음성 입력 검사, 전사문 정리, 비식별화, 전사 사용 사례(가짜 STT 클라이언트)."""

from __future__ import annotations

import asyncio
import base64
import unittest

from ax_g_ai.errors import InvalidAudioError, SpeechNotRecognizedError, SttFailedError
from ax_g_ai.prompts.speech import DEFAULT_STT_PROMPT, STT_PROMPT_MAX_CHARS
from ax_g_ai.services.ports import SpeechText
from ax_g_ai.services.speech import SpeechTranscriber, clean_transcript, decode_audio, redact_transcript

SAMPLES = {
    "webm": b"\x1a\x45\xdf\xa3" + b"\x00" * 16,
    "ogg": b"OggS" + b"\x00" * 16,
    "wav": b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 8,
    "flac": b"fLaC" + b"\x00" * 16,
    "mp3": b"ID3" + b"\x00" * 16,
    "m4a": b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 8,
    "mp4": b"\x00\x00\x00\x20ftypisom" + b"\x00" * 8,
}


def encoded(audio: bytes) -> str:
    return base64.b64encode(audio).decode("ascii")


class DecodeAudioTest(unittest.TestCase):
    def test_accepts_each_supported_format_with_its_signature(self) -> None:
        for audio_format, audio in SAMPLES.items():
            with self.subTest(audio_format=audio_format):
                self.assertEqual(decode_audio(encoded(audio), audio_format, 1024), audio)  # type: ignore[arg-type]
        self.assertEqual(decode_audio("data:audio/webm;base64," + encoded(SAMPLES["webm"]), "webm", 1024), SAMPLES["webm"])
        self.assertEqual(decode_audio(encoded(b"\xff\xfb\x90\x00" + b"\x00" * 8), "mp3", 1024)[:2], b"\xff\xfb")  # 프레임 동기

    def test_rejects_bad_base64_wrong_signature_empty_and_oversized_audio(self) -> None:
        cases = {
            "audio_not_base64": ("not base64!!", "webm", 1024),
            "audio_format_mismatch": (encoded(SAMPLES["ogg"]), "webm", 1024),
            # 20바이트 음성, 상한 18바이트: 길이 추정(28자)은 통과하고 복호화 뒤 크기 검사에서 거부된다.
            "audio_size": (encoded(SAMPLES["webm"]), "webm", 18),
        }
        for reason, (value, audio_format, limit) in cases.items():
            with self.subTest(reason=reason), self.assertRaises(InvalidAudioError) as caught:
                decode_audio(value, audio_format, limit)  # type: ignore[arg-type]
            self.assertEqual(str(caught.exception), reason)
        # 상한을 크게 넘는 입력은 복호화하기 전에 길이로 거부한다.
        with self.assertRaises(InvalidAudioError) as caught:
            decode_audio("A" * 10_000, "webm", 1024)
        self.assertEqual(str(caught.exception), "audio_too_large")


class CleanTranscriptTest(unittest.TestCase):
    def test_keeps_clinical_sentences_that_n_note_filter_deleted(self) -> None:
        for text in ("혈압은 좋아요, 아스피린 용량 확인 부탁해요", "컨디션 좋아요 내일 아침 CBC 다시 부탁드립니다",
                     "자막처럼 보이는 글자 말고 메트포르민 500mg 하루 두 번"):
            with self.subTest(text=text):
                self.assertEqual(clean_transcript(text), (clean_transcript(text).__class__(text, 0)))

    def test_removes_only_whole_known_hallucination_sentences(self) -> None:
        self.assertEqual(clean_transcript("시청해 주셔서 감사합니다.").text, "")
        result = clean_transcript("메트포르민 용량은? 시청해 주셔서 감사합니다.")
        self.assertEqual((result.text, result.removed), ("메트포르민 용량은?", 1))
        result = clean_transcript("구독과 좋아요 부탁드립니다.\nINR 2.5인데 와파린 줄일까?")
        self.assertEqual((result.text, result.removed), ("INR 2.5인데 와파린 줄일까?", 1))
        self.assertEqual(clean_transcript("MBC 뉴스 김철수입니다.").text, "")

    def test_collapses_decoding_loops_and_keeps_numbers_and_separators(self) -> None:
        result = clean_transcript("네. 네. 네. 네. eGFR 30이면 메트포르민 500mg?")
        self.assertEqual((result.text, result.removed), ("네. eGFR 30이면 메트포르민 500mg?", 3))
        result = clean_transcript("아 아 아 아 아 아 와파린 2.5mg")
        self.assertEqual((result.text, result.removed), ("아 와파린 2.5mg", 1))
        self.assertEqual(clean_transcript("Cr 1.8이에요.\nK 5.6은?").text, "Cr 1.8이에요.\nK 5.6은?")
        # 두 번 반복은 루프로 보지 않는다.
        self.assertEqual(clean_transcript("네. 네. 진행해 주세요.").text, "네. 네. 진행해 주세요.")


class RedactTranscriptTest(unittest.TestCase):
    def test_replaces_each_kind_of_explicit_identifier(self) -> None:
        cases = {
            "성함은 홍길동이고 연락처는 010-1234-5678입니다": ("성함은 [이름]이고 연락처는 [전화번호]입니다", 2),
            "김철수님 eGFR 45인데 메트포르민 계속?": ("[이름]님 eGFR 45인데 메트포르민 계속?", 1),
            "홍길동 씨 혈압 140": ("[이름] 씨 혈압 140", 1),
            "보호자명: 이영희": ("보호자명: [이름]", 1),
            "환자번호 12345678 생년월일은 1960년 3월 2일": ("환자번호 [등록번호] 생년월일은 [생년월일]", 2),
            "등록번호는 A1234567": ("등록번호는 [등록번호]", 1),
            "생년월일 1960-03-02": ("생년월일 [생년월일]", 1),
            "주민번호 900101-1234567": ("주민번호 [주민등록번호]", 1),
            "공일공 일이삼사 오육칠팔이에요": ("[전화번호]이에요", 1),
            "02 123 4567로 연락": ("[전화번호]로 연락", 1),
            "이메일 a.b@x.com": ("이메일 [이메일]", 1),
        }
        for text, (expected, count) in cases.items():
            with self.subTest(text=text):
                self.assertEqual(redact_transcript(text), redact_transcript(text).__class__(expected, count))

    def test_keeps_drug_names_titles_and_clinical_numbers(self) -> None:
        for text in ("성분 이름은 심바스타틴이고 정맥주사 가능?", "김 교수님, 박사님 의견", "선생님 아스피린 100mg",
                     "전공의님이 Cr 1.8 확인", "정선생님 처방", "마음씨 좋은 보호자", "혈압 120/80 맥박 98 체온 36.5",
                     "날짜는 2026-12-03, eGFR 45", "INR 2.5 와파린 5mg 하루 한 번"):
            with self.subTest(text=text):
                self.assertEqual(redact_transcript(text).text, text)


class FakeClient:
    provider, model = "openai", "gpt-4o-transcribe"

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text, self.error, self.calls = text, error, []

    async def transcribe(self, audio, audio_format, *, language, prompt):
        self.calls.append((audio, audio_format, language, prompt))
        if self.error is not None:
            raise self.error
        return SpeechText(self.text, language)

    async def aclose(self) -> None:
        return None


class SpeechTranscriberTest(unittest.TestCase):
    def transcribe(self, client: FakeClient):
        transcriber = SpeechTranscriber(client, prompt=DEFAULT_STT_PROMPT, prompt_version="stt-clinical-v1", max_audio_bytes=1024)
        return asyncio.run(transcriber.transcribe(SAMPLES["webm"], "webm", "ko"))

    def test_cleans_then_redacts_and_logs_counts_only(self) -> None:
        client = FakeClient("성함은 홍길동이고 메트포르민 용량은? 시청해 주셔서 감사합니다.")
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            result = self.transcribe(client)
        self.assertEqual(result.text, "성함은 [이름]이고 메트포르민 용량은?")
        self.assertEqual((result.removed_segments, result.redaction_count, result.language), (1, 1, "ko"))
        self.assertEqual((result.provider, result.model), ("openai", "gpt-4o-transcribe"))
        self.assertEqual(client.calls, [(SAMPLES["webm"], "webm", "ko", DEFAULT_STT_PROMPT)])
        output = "\n".join(logs.output)
        self.assertIn("stt_usage provider=openai", output)
        self.assertIn("prompt_version=stt-clinical-v1", output)
        for content in ("홍길동", "메트포르민", "[이름]"):
            self.assertNotIn(content, output)

    def test_empty_after_cleaning_is_not_recognized(self) -> None:
        for text in ("", "   ", "시청해 주셔서 감사합니다."):
            with self.subTest(text=text), self.assertLogs("uvicorn.error", level="INFO"), \
                    self.assertRaises(SpeechNotRecognizedError):
                self.transcribe(FakeClient(text))

    def test_engine_failure_is_logged_by_reason_and_propagated(self) -> None:
        with self.assertLogs("uvicorn.error", level="WARNING") as logs, self.assertRaises(SttFailedError):
            self.transcribe(FakeClient(error=SttFailedError("stt_timeout")))
        self.assertIn("reason=stt_timeout", "\n".join(logs.output))


class DefaultPromptTest(unittest.TestCase):
    def test_default_prompt_fits_the_whisper_limit_and_has_no_patient_data(self) -> None:
        self.assertLessEqual(len(DEFAULT_STT_PROMPT), STT_PROMPT_MAX_CHARS)
        self.assertEqual(redact_transcript(DEFAULT_STT_PROMPT).count, 0)


if __name__ == "__main__":
    unittest.main()
