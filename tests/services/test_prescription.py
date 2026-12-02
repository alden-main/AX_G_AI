"""R-F36: 처방전 OCR 텍스트의 코드 추출과 DUR 제품표·참조 DB 대조(결정적)."""

from __future__ import annotations

import shutil
import unittest

from ax_g_ai.errors import PrescriptionNotReadableError
from ax_g_ai.services.ports import MedicineReference
from ax_g_ai.services.prescription import (
    MAX_DRUG_CODES,
    PrescriptionCodes,
    analyze,
    dur_assessment,
    extract_codes,
    prescription_notice,
)
from tests.services.test_drug_info import fixture_drug_info
from tests.services.test_dur_check import REPO_SNAPSHOT, checker_from_snapshot, fixture_snapshot

OCR_TEXT = """처방전 환자성명 홍길동 주민등록번호 900101-1234567 9001011234567
요양기관번호 12345678 전화번호 02-123-4567 01012345678
질병분류기호 E11.9 I10 비타민B12정
111111111 클래리정 1 2 7
222222222 심바정 1 1 7
999999999 모르는정 1 1 7
111111111 클래리정(중복)"""


class ReferenceStub:
    def __init__(self, medicines: dict[str, MedicineReference], diseases: dict[str, str]) -> None:
        self._medicines, self._diseases = medicines, diseases

    def medicine(self, code: object) -> MedicineReference | None:
        return self._medicines.get(str(code))

    def disease(self, code: object) -> str | None:
        return self._diseases.get(str(code))

    def search_question(self, question: str) -> list[dict[str, str]]:
        return []


class ExtractCodesTest(unittest.TestCase):
    def test_reads_insurance_and_kcd_codes_but_not_identifiers_or_product_names(self) -> None:
        codes = extract_codes(OCR_TEXT)
        self.assertEqual(codes.drug_codes, ("111111111", "222222222", "999999999"))
        # 3자리 코드(I10)도 읽고 소수점은 뺀다. "비타민B12"는 제품명 일부라 상병이 아니다.
        self.assertEqual(codes.disease_codes, ("E119", "I10"))

    def test_identifier_numbers_never_become_drug_codes(self) -> None:
        for text in ("9001011234567", "01012345678", "0212345678", "12345678", "900101-1234567"):
            with self.subTest(text=text):
                self.assertEqual(extract_codes(text).drug_codes, ())

    def test_code_counts_are_limited(self) -> None:
        text = " ".join(f"{100000000 + number}" for number in range(MAX_DRUG_CODES + 5))
        self.assertEqual(len(extract_codes(text).drug_codes), MAX_DRUG_CODES)


class AnalyzeTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = fixture_snapshot()
        self.addCleanup(shutil.rmtree, directory.parent)
        self.dur = checker_from_snapshot(directory)

    def test_dur_products_are_confirmed_and_checked_and_the_rest_stay_unmapped(self) -> None:
        analysis = analyze(extract_codes(OCR_TEXT), self.dur)
        self.assertEqual([(m.code, m.product_name, m.ingredient_name, m.source) for m in analysis.medicines], [
            ("111111111", "클래리정", "clarithromycin", "dur"), ("222222222", "심바정", "simvastatin", "dur"),
        ])
        self.assertEqual(analysis.unmapped_codes, ["999999999"])
        # 출처 표시 전용(참조 DB 없음): 상병 이름은 비워 둔다.
        self.assertEqual([(d.code, d.name) for d in analysis.diseases], [("E119", None), ("I10", None)])
        self.assertFalse(analysis.reference_data_used)
        alerts = analysis.medication_alerts
        assert alerts is not None
        self.assertEqual([alert.type for alert in alerts.alerts], ["병용금기"])
        payload = analysis.payload()
        self.assertNotIn("홍길동", str(payload))
        self.assertEqual(payload["medication_alerts"]["source"]["license"], "KOGL Type 1 (공공누리 제1유형 — 출처표시)")
        self.assertIn("clarithromycin", analysis.search_query())
        self.assertEqual(dur_assessment(analysis), {"medication_alerts": payload["medication_alerts"]})

    def test_age_and_pregnancy_inputs_reach_the_dur_check(self) -> None:
        analysis = analyze(PrescriptionCodes(("222222222",), ()), self.dur, sex="female", age_years=30, pregnant=True)
        assert analysis.medication_alerts is not None
        self.assertIn("임부금기", [alert.type for alert in analysis.medication_alerts.alerts])
        unknown = analyze(PrescriptionCodes(("222222222",), ()), self.dur)
        assert unknown.medication_alerts is not None
        self.assertEqual(unknown.medication_alerts.alerts, [])

    def test_reference_data_only_fills_in_when_given(self) -> None:
        references = ReferenceStub(
            {"111111111": MedicineReference("클래리정", "세균 감염 치료", "간장애 주의"),
             "999999999": MedicineReference("참조정", "두통", None)},
            {"E119": "합병증을 동반하지 않은 2형 당뇨병"},
        )
        analysis = analyze(extract_codes(OCR_TEXT), self.dur, references)
        first = analysis.medicines[0]
        self.assertEqual((first.source, first.efficacy, first.precautions), ("dur", "세균 감염 치료", "간장애 주의"))
        self.assertEqual((analysis.medicines[2].code, analysis.medicines[2].source), ("999999999", "reference"))
        self.assertEqual(analysis.unmapped_codes, [])
        self.assertEqual(analysis.diseases[0].name, "합병증을 동반하지 않은 2형 당뇨병")
        self.assertTrue(analysis.reference_data_used)

    def test_without_dur_every_drug_code_is_unmapped_and_no_alerts(self) -> None:
        analysis = analyze(extract_codes(OCR_TEXT), None)
        self.assertEqual((analysis.medicines, analysis.medication_alerts), ([], None))
        self.assertEqual(len(analysis.unmapped_codes), 3)

    def test_no_codes_is_not_readable(self) -> None:
        with self.assertRaises(PrescriptionNotReadableError):
            analyze(extract_codes("처방전 홍길동 내과의원"), self.dur)

    def test_notice_lists_what_the_server_recognized(self) -> None:
        notice = prescription_notice(analyze(extract_codes(OCR_TEXT), self.dur))
        self.assertTrue(notice.startswith("\n\n[처방전 인식 결과]\n"))
        self.assertIn("• 약: 클래리정 (clarithromycin)", notice)
        self.assertIn("목록에서 확인하지 못한 약 코드 1개", notice)
        self.assertIn("E119 (이름 미확인), I10 (이름 미확인)", notice)


@unittest.skipUnless((REPO_SNAPSHOT / "manifest.json").is_file(), "data/dur snapshot not built")
class RepositoryPrescriptionTest(unittest.TestCase):
    def test_real_dur_product_codes_are_confirmed(self) -> None:
        dur = checker_from_snapshot(REPO_SNAPSHOT)
        analysis = analyze(extract_codes("055102280 클로시드정 1 2 5"), dur)
        self.assertEqual([(m.code, m.ingredient_name) for m in analysis.medicines], [("055102280", "clarithromycin")])


class DrugInfoAnalysisTest(unittest.TestCase):
    """R-F39·R-F40: 공개 약 정보·상병명 연결, 출처, 데이터 요약."""

    def setUp(self) -> None:
        directory = fixture_snapshot()
        self.addCleanup(shutil.rmtree, directory.parent)
        self.dur = checker_from_snapshot(directory)

    def test_public_drug_information_and_disease_names_are_attached_with_sources(self) -> None:
        analysis = analyze(extract_codes(OCR_TEXT), self.dur, drug_info=fixture_drug_info(), age_years=30, sex="female", pregnant=True)
        first, second = analysis.medicines
        self.assertEqual((first.info_source, first.usage), ("mfds_easy_drug", "성인은 1회 1정, 1일 1회 복용합니다."))
        self.assertEqual(first.interactions, "다른 혈압약과 함께 먹을 때 주의하십시오.")
        self.assertEqual(second.precautions, "이 약을 먹기 전에 알레르기가 있으면 알리십시오.")
        # DUR 제품명은 그대로(공개 정보는 설명만 붙인다). DUR에 없는 코드는 여전히 확인 못한 코드다.
        self.assertEqual(first.source, "dur")
        self.assertEqual(analysis.unmapped_codes, ["999999999"])
        self.assertEqual([(d.code, d.name) for d in analysis.diseases], [("E119", "합병증을 동반하지 않은 2형 당뇨병"), ("I10", None)])
        self.assertEqual([source["id"] for source in analysis.sources],
                         ["KR-HIRA-DRUG-STANDARD-CODE", "KR-MFDS-EASY-DRUG", "KR-HIRA-DISEASE-MASTER"])
        self.assertFalse(analysis.reference_data_used)

        summary = analysis.summary
        assert summary is not None
        self.assertEqual([(item.code, item.purpose) for item in summary.items],
                         [("111111111", "이 약은 고혈압에 사용합니다."), ("222222222", "이 약은 위염에 사용합니다.")])
        self.assertEqual((summary.unmapped_count, summary.alert_count), (1, len(analysis.medication_alerts.alerts)))  # type: ignore[union-attr]
        self.assertIn("병용금기", summary.alert_types)
        self.assertEqual(len(summary.alert_types), len(set(summary.alert_types)))

        notice = prescription_notice(analysis)
        self.assertIn("— 이 약은 고혈압에 사용합니다.", notice)
        self.assertIn("출처: 건강보험심사평가원 약가마스터", notice)
        self.assertIn("E119 (합병증을 동반하지 않은 2형 당뇨병)", notice)

    def test_without_public_data_the_result_keeps_the_previous_shape(self) -> None:
        analysis = analyze(extract_codes(OCR_TEXT), self.dur)
        self.assertTrue(all(medicine.info_source is None and medicine.usage is None for medicine in analysis.medicines))
        self.assertEqual(analysis.sources, [])
        assert analysis.summary is not None
        self.assertTrue(all(item.purpose is None for item in analysis.summary.items))
        self.assertNotIn("출처:", prescription_notice(analysis))
        self.assertIn("• 약: 클래리정 (clarithromycin)\n", prescription_notice(analysis))

    def test_public_data_wins_over_the_unattributed_reference_db(self) -> None:
        references = ReferenceStub({"111111111": MedicineReference("참조명", "참조 효능", "참조 주의")}, {"I10": "본태성 고혈압"})
        analysis = analyze(extract_codes(OCR_TEXT), self.dur, references, drug_info=fixture_drug_info())
        self.assertEqual((analysis.medicines[0].efficacy[:9], analysis.medicines[0].info_source), ("이 약은 고혈압에", "mfds_easy_drug"))  # type: ignore[index]
        self.assertEqual([d.name for d in analysis.diseases], ["합병증을 동반하지 않은 2형 당뇨병", "본태성 고혈압"])


if __name__ == "__main__":
    unittest.main()
