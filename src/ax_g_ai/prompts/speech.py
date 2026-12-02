"""의료진 음성 질의 STT 문맥 힌트(D-39).

설계상 위치: 프롬프트 데이터. ``runtime``이 ``AX_G_STT_PROMPT``가 없을 때 이 기본값을 STT 엔진에 넘긴다.

역할: Whisper 계열은 프롬프트를 "앞 구간의 전사문"으로 보고 철자를 따라 쓰므로, 자주 나오는 검사 약어·성분명을 적어 두면
그 철자로 전사할 가능성이 높아진다. 환자 정보·EMR 값은 넣지 않는다. Whisper는 프롬프트를 약 224토큰까지만 쓰고 앞부분부터
버리므로 200자 이하로 둔다(설정 검증과 같은 상한). 초기 성분명은 말뭉치 개념(``text_data/corpus/drug_concepts.jsonl``)에서
규칙이 많이 참조하는 성분과 흔한 처방 성분으로 골랐다. 목록을 바꾸는 것은 모델 품질 변경이므로 STT 평가(P-R16)와 함께 한다.
"""

from __future__ import annotations

from typing import Final

STT_PROMPT_VERSION: Final = "stt-clinical-v1"
STT_PROMPT_MAX_CHARS: Final = 200
DEFAULT_STT_PROMPT: Final = (
    "의료진의 임상 질문입니다. eGFR, CrCl, HbA1c, BUN, Cr, AST, ALT, INR, CBC, DUR, mg, mL, "
    "메트포르민, 카르바마제핀, 발프로산, 레보티록신, 가바펜틴, 라모트리진, 프레드니솔론, 아세트아미노펜, 와파린, 아스피린"
)
