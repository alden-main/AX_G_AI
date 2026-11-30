"""처방전 OCR 텍스트를 약·상병 코드로 읽고 출처 있는 목록과 대조하는 결정적 분석(D-29, R-F36).

설계상 위치: 서비스 계층(일반 사용자 프로필). ``consumer_api``가 OCR 텍스트를 ``extract_codes``로 읽고, 요청의 말뭉치 스냅샷에 붙은
DUR 점검기와(설정 시) 참조 DB로 ``analyze``한 결과를 SSE ``meta.prescription``과 Provider 입력에 쓴다. ``prescription_notice``는
설명 끝에 붙이는 서버 블록이다.

역할: 약은 9자리 보험 제품코드, 상병은 KCD 코드만 뽑는다. 약 코드는 DUR 제품표(공공누리 제1유형)와 일치할 때만 약으로 확정하고,
제품명 글자로 약을 추정하지 않는다(OCR 오인식이 다른 약으로 이어질 수 있다). 출처가 확인되지 않은 참조 DB는 호출자가 넘길 때만
(출처 표시 전용이 아닐 때) 이름·효능·주의사항 보강에 쓴다. OCR 원문은 결과에 담지 않는다(이름·주민번호·기관 정보가 섞여 있다).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ax_g_ai.errors import PrescriptionNotReadableError
from ax_g_ai.services.clinical_recommendation.schema import MedicationAlerts
from ax_g_ai.services.dur_check import DurChecker
from ax_g_ai.services.ports import ReferenceLookup

MAX_DRUG_CODES = 30
MAX_DISEASE_CODES = 10
# 앞뒤가 숫자가 아닌 9자리: 주민번호(13자리)·전화번호(10~11자리)에서 잘라 내지 않는다.
_DRUG_CODE = re.compile(r"(?<!\d)\d{9}(?!\d)")
# KCD: 영문 대문자 1자 + 숫자 2자리 + 선택 세부 1~2자리(소수점 허용). 앞이 영문·숫자·한글이면 제품명 일부("비타민B12")로 본다.
_DISEASE_CODE = re.compile(r"(?<![A-Za-z0-9가-힣])([A-Z]\d{2})(?:\.?(\d{1,2}))?(?![0-9A-Za-z])")


@dataclass(frozen=True)
class PrescriptionCodes:
    """OCR 텍스트에서 읽은 코드(등장 순서, 중복 없음)."""

    drug_codes: tuple[str, ...]
    disease_codes: tuple[str, ...]


class PrescribedMedicine(BaseModel):
    """처방전에서 확인한 약 하나."""

    model_config = ConfigDict(extra="forbid")

    code: str
    product_name: str
    ingredient_name: str | None = None
    # dur: 심평원 DUR 제품표(출처 표시) / reference: 출처 미확인 참조 DB(출처 표시 전용이 아닐 때만)
    source: Literal["dur", "reference"]
    efficacy: str | None = None
    precautions: str | None = None


class PrescribedDisease(BaseModel):
    """처방전에서 읽은 상병 코드(이름은 참조 DB가 있을 때만)."""

    model_config = ConfigDict(extra="forbid")

    code: str
    name: str | None = None


class PrescriptionAnalysis(BaseModel):
    """처방전 분석 결과(SSE ``meta.prescription``, Provider 입력). OCR 원문은 담지 않는다."""

    model_config = ConfigDict(extra="forbid")

    medicines: list[PrescribedMedicine]
    unmapped_codes: list[str]
    diseases: list[PrescribedDisease]
    medication_alerts: MedicationAlerts | None = None
    reference_data_used: bool = False

    def payload(self) -> dict[str, Any]:
        """API·프롬프트용 사전(``medication_alerts``는 DUR 점검기가 있을 때만)."""
        data = self.model_dump(mode="json", exclude={"medication_alerts"})
        if self.medication_alerts is not None:
            data["medication_alerts"] = self.medication_alerts.model_dump(mode="json")
        return data

    def search_query(self) -> str:
        """근거 검색 질의: 인식한 성분명·제품명과 상병명(코드는 넣지 않는다)."""
        names = [medicine.ingredient_name or medicine.product_name for medicine in self.medicines]
        names += [disease.name for disease in self.diseases if disease.name]
        return " ".join(dict.fromkeys(names))


def extract_codes(text: str) -> PrescriptionCodes:
    """OCR 텍스트에서 약(9자리 보험 제품코드)·상병(KCD, 소수점 없는 형태) 코드를 뽑는다(결정적, R-F36).

    출력: 등장 순서·중복 제거·개수 제한(약 ``MAX_DRUG_CODES``, 상병 ``MAX_DISEASE_CODES``)을 적용한 ``PrescriptionCodes``.
    """
    drugs = _first(_DRUG_CODE.findall(text), MAX_DRUG_CODES)
    diseases = _first((head + (detail or "") for head, detail in _DISEASE_CODE.findall(text)), MAX_DISEASE_CODES)
    return PrescriptionCodes(drugs, diseases)


def analyze(
    codes: PrescriptionCodes, dur: DurChecker | None, references: ReferenceLookup | None = None, *,
    age_years: float | None = None, sex: str | None = None, pregnant: bool | None = None,
) -> PrescriptionAnalysis:
    """코드를 출처 있는 목록과 대조하고 DUR 점검을 붙인다.

    역할: 약 코드는 DUR 제품표에 있으면 그 제품명·성분명으로 확정하고, 참조 DB가 있으면 효능·주의사항을 덧붙인다. DUR 표에 없고
        참조 DB에만 있으면 참조 DB 이름으로 넣는다(``source: reference``). 어디에도 없으면 ``unmapped_codes``. 상병 이름은 참조 DB가
        있을 때만 채운다. DUR 점검은 확인한 약 전체에 나이·성별·임신 여부(모르면 ``None`` — 병용금기만 판정된다)로 한다.
    입력:
        codes: ``extract_codes`` 결과.
        dur: 요청 스냅샷의 DUR 점검기(없으면 DUR 대조·점검 없음).
        references: 참조 DB 조회기(출처 표시 전용이면 ``None``).
        age_years, sex, pregnant: 사용자가 알려 준 값(선택).
    출력: ``PrescriptionAnalysis``.
    예외: 약·상병 코드가 하나도 없으면 ``PrescriptionNotReadableError``.
    """
    if not codes.drug_codes and not codes.disease_codes:
        raise PrescriptionNotReadableError("no prescription codes")
    medicines: list[PrescribedMedicine] = []
    unmapped: list[str] = []
    for code in codes.drug_codes:
        product = dur.product(code) if dur is not None else None
        reference = references.medicine(code) if references is not None else None
        if product is not None:
            medicines.append(PrescribedMedicine(
                code=code, product_name=str(product["product_name"]), ingredient_name=product.get("ingredient_name"), source="dur",
                efficacy=reference.efficacy if reference else None, precautions=reference.precautions if reference else None,
            ))
        elif reference is not None:
            medicines.append(PrescribedMedicine(
                code=code, product_name=reference.name_ko, source="reference", efficacy=reference.efficacy,
                precautions=reference.precautions,
            ))
        else:
            unmapped.append(code)
    diseases = [PrescribedDisease(code=code, name=references.disease(code) if references is not None else None)
                for code in codes.disease_codes]
    alerts = None
    if dur is not None and medicines:
        alerts = dur.check([(medicine.code, medicine.product_name) for medicine in medicines if medicine.source == "dur"],
                           age_years=age_years, sex=sex, pregnant=pregnant)
    return PrescriptionAnalysis(medicines=medicines, unmapped_codes=unmapped, diseases=diseases, medication_alerts=alerts,
                                reference_data_used=references is not None)


def prescription_notice(analysis: PrescriptionAnalysis) -> str:
    """설명 끝에 붙이는 인식 결과 블록(코드가 만든다, 문장 검증 대상 아님).

    역할: 확인한 약(제품명·성분명), 목록에서 확인하지 못한 코드 수, 상병 코드(이름 또는 '이름 미확인')를 한 줄씩 쓴다. 앞에 빈 줄을 둔다.
    """
    lines = [f"• 약: {medicine.product_name}" + (f" ({medicine.ingredient_name})" if medicine.ingredient_name else "")
             for medicine in analysis.medicines]
    if analysis.unmapped_codes:
        lines.append(f"• 목록에서 확인하지 못한 약 코드 {len(analysis.unmapped_codes)}개 — 처방전 원본이나 약사에게 확인하세요")
    if analysis.diseases:
        lines.append("• 상병 코드: " + ", ".join(f"{disease.code} ({disease.name or '이름 미확인'})" for disease in analysis.diseases))
    return "\n\n[처방전 인식 결과]\n" + "\n".join(lines)


def dur_assessment(analysis: PrescriptionAnalysis) -> Mapping[str, Any] | None:
    """``answer_review.dur_notice``에 넘길 형태(``{"medication_alerts": …}``). DUR 점검을 안 했으면 ``None``."""
    if analysis.medication_alerts is None:
        return None
    return {"medication_alerts": analysis.medication_alerts.model_dump(mode="json")}


def _first(values: Iterable[str], limit: int) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))[:limit]
