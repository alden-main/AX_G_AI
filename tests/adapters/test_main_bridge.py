from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path

from ax_g_ai.adapters.main_bridge import RawEmrPayloadMapper
from ax_g_ai.adapters.sqlite_reference_lookup import SqliteReferenceLookup
from ax_g_ai.errors import PatientContextUnavailableError, PatientMismatchError


class RawEmrPayloadMapperTest(unittest.TestCase):
    def setUp(self) -> None:
        fixture = Path(__file__).parents[2] / "emr_test.json"
        self.payload = json.loads(fixture.read_text(encoding="utf-8"))
        self.mapper = RawEmrPayloadMapper()

    def test_maps_known_lists_and_excludes_null_values_and_identifiers(self) -> None:
        context = self.mapper.map("pid-4356", self.payload)

        self.assertEqual(len(context.data["blood_pressure"]), 3)
        self.assertEqual(context.data["blood_pressure"][-1]["dbp"], 83)
        self.assertNotIn("sbp", context.data["blood_pressure"][-1])
        self.assertNotIn("timing_type", context.data["blood_sugar"][0])
        self.assertEqual(context.data["blood_sugar"][2]["timing_type"], "식전")
        self.assertEqual(context.data["lab_results"], [{"test_date": "2026-09-04T09:00:00+09:00", "value": "6.8", "exam_code": "HbA1c", "item_name": "당화혈색소"}])
        self.assertEqual(context.updated_at.isoformat(), "2026-09-04T09:00:00+09:00")
        rendered = json.dumps(context.data, ensure_ascii=False)
        for forbidden in ("홍길동", "doc-5567", "임꺽정"):
            self.assertNotIn(forbidden, rendered)
        # Prescription fields beyond the normalized ones (복용 지시) reach the model too.
        self.assertEqual(context.data["prescriptions"][0]["instructions"], "하루 3번 15mg 투약하세요")

    def test_every_clinical_field_reaches_the_prompt_and_empty_lists_are_recorded_as_none(self) -> None:
        context = self.mapper.map("patient-1", {
            "patient": {"patientId": "patient-1", "patientName": "홍길동"},
            "calculationContext": {"age_years": 34, "sex": "female", "weight_kg": 58, "serum_creatinine_mg_dl": 1.8},
            "labResultList": [{"examCode": "2160-0", "itemName": "Creatinine", "value": "1.8", "unit": "mg/dL",
                               "testDate": "2026-09-20T09:00:00", "referenceRange": "0.5-1.1", "abnormalFlag": "H", "doctorId": "doc-1"}],
            "bloodPressureList": [{"measuredAt": "2026-09-20T09:00:00", "sbp": 130, "dbp": 80, "pulse": 72}],
            "diagnosisList": [{"diagnosisCode": "E11.9", "kcdName": "제2형 당뇨병", "diagnosisDate": "2026-01-02"}],
            "medicineDtailList": [],
            "allergyList": [{"allergen": "penicillin"}],
        })

        data = context.data
        self.assertEqual(data["calculation_context"], {"age_years": 34, "sex": "female", "weight_kg": 58, "serum_creatinine_mg_dl": 1.8})
        self.assertEqual(data["lab_results"][0], {"test_date": "2026-09-20T09:00:00+09:00", "value": "1.8", "exam_code": "2160-0",
                                                  "item_name": "Creatinine", "unit": "mg/dL", "referenceRange": "0.5-1.1", "abnormalFlag": "H"})
        self.assertEqual(data["blood_pressure"][0]["pulse"], 72)
        self.assertEqual(data["diagnoses"][0]["diagnosisDate"], "2026-01-02")
        self.assertEqual(data["recorded_none"], ["처방"])  # sent empty: recorded as none, unlike a list that was not sent
        self.assertNotIn("prescriptions", data)
        self.assertEqual(data["additional_clinical_data"], {"allergyList": [{"allergen": "penicillin"}]})
        rendered = json.dumps(data, ensure_ascii=False)
        self.assertNotIn("doc-1", rendered)
        self.assertNotIn("홍길동", rendered)
        self.assertEqual(context.rule_source["calculationContext"]["serum_creatinine_mg_dl"], 1.8)

    def test_null_or_missing_lists_are_omitted_and_server_time_is_used_without_dates(self) -> None:
        context = self.mapper.map("patient-1", {"patient": {"patientId": "patient-1"}, "bloodPressureList": None}, prepared_at=datetime.fromisoformat("2026-09-22T10:30:00+09:00"))

        self.assertEqual(context.data, {"calculation_input_needed": ["BMI·체표면적 계산에는 체중(kg)과 키(cm) 입력이 필요합니다.", "Cockcroft–Gault CrCl 계산에는 연령, 성별(male/female), 체중(kg), 혈청 크레아티닌(mg/dL) 입력이 필요합니다.", "CKD-EPI 2021 eGFR 계산에는 연령, 성별(male/female), 혈청 크레아티닌(mg/dL) 입력이 필요합니다."]})
        self.assertEqual(context.updated_at.isoformat(), "2026-09-22T10:30:00+09:00")

    def test_blood_pressure_rows_without_values_do_not_advance_the_update_time(self) -> None:
        payload = {"patient": {"patientId": "patient-1"}, "bloodPressureList": [
            {"measuredAt": "2026-09-20T09:00:00", "sbp": 130, "dbp": 80},
            {"measuredAt": "2026-09-21T09:00:00", "sbp": 128},  # one side only: kept
            {"measuredAt": "2026-09-22T09:00:00", "sbp": None, "dbp": None},  # no value: dropped, time ignored
        ]}
        context = self.mapper.map("patient-1", payload, prepared_at=datetime.fromisoformat("2026-09-23T10:30:00+09:00"))

        self.assertEqual([row["measured_at"] for row in context.data["blood_pressure"]],  # type: ignore[union-attr]
                         ["2026-09-20T09:00:00+09:00", "2026-09-21T09:00:00+09:00"])
        self.assertEqual(context.updated_at.isoformat(), "2026-09-21T09:00:00+09:00")

    def test_patient_mismatch_and_schema_failures_are_typed_with_safe_diagnostics(self) -> None:
        with self.assertRaises(PatientMismatchError):
            self.mapper.map("other", self.payload)
        with self.assertRaises(PatientContextUnavailableError) as missing:
            self.mapper.map("patient-1", {"success": False})
        with self.assertRaises(PatientContextUnavailableError) as blank:
            self.mapper.map("patient-1", {"patient": {"patientId": " "}})
        self.assertEqual(missing.exception.failure, "emr_payload.patient:missing_or_not_object")
        self.assertEqual(blank.exception.failure, "emr_payload.patient.patientId:missing_or_blank")

    def test_identifiers_nested_in_allowed_fields_are_removed(self) -> None:
        context = self.mapper.map("patient-1", {
            "patient": {"patientId": "patient-1", "patientName": "홍길동"},
            "medicineDtailList": [{"medCode": "100", "dosage": {"amount": 1, "doctorId": "doc-1"}}],
            "calculationContext": {"weight_kg": 70, "height_cm": 170},
        })

        rendered = json.dumps(context.data, ensure_ascii=False)
        self.assertEqual(context.data["prescriptions"], [{"med_code": "100", "dosage": {"amount": 1}}])
        self.assertNotIn("홍길동", rendered)
        self.assertNotIn("doc-1", rendered)
        # Calculation names are clinical labels, not identifiers.
        self.assertTrue(all("name" in result for result in context.data["calculation_results"]))

    def test_maps_the_bridge_data_envelope_and_additional_deidentified_clinical_fields(self) -> None:
        context = self.mapper.map("patient-1", {
            "data": {
                "patient": {"patientId": "patient-1"},
                "bloodPressureList": [
                    {"measuredAt": "2026-08-13 19:00:00", "sbp": "112", "dbp": None},
                    {"measuredAt": "2026-08-13 18:00:00", "sbp": None, "dbp": "60"},
                ],
                "diagnosisList": [{"kcdCode": "E11.9", "kcdName": "2형 당뇨병"}],
                "unrecognizedList": [{"value": "활용할 임상 정보", "patientId": "patient-1"}],
            }
        })

        self.assertEqual(context.data["blood_pressure"], [
            {"measured_at": "2026-08-13T19:00:00+09:00", "unit": "mmHg", "sbp": "112"},
            {"measured_at": "2026-08-13T18:00:00+09:00", "unit": "mmHg", "dbp": "60"},
        ])
        self.assertEqual(context.data["diagnoses"], [{"code": "E11.9", "name_ko": "2형 당뇨병"}])
        self.assertEqual(context.data["additional_clinical_data"], {"unrecognizedList": [{"value": "활용할 임상 정보"}]})

    def test_enriches_a_prescription_from_the_optional_sqlite_reference_data(self) -> None:
        import sqlite3
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            database = Path(directory) / "reference.sqlite"
            with sqlite3.connect(database) as connection:
                connection.execute(
                    """CREATE TABLE medicines (
                    source_kd_code TEXT PRIMARY KEY, kd_code TEXT NOT NULL,
                    name_ko TEXT NOT NULL, efficacy TEXT, usage TEXT, precautions TEXT
                    )"""
                )
                connection.execute(
                    """INSERT INTO medicines VALUES
                    ('100', '100', '참조 약품', '참조 효능', '참조 용법', '참조 주의사항')"""
                )
                connection.execute(
                    "CREATE TABLE diseases (code TEXT PRIMARY KEY, name_ko TEXT NOT NULL)"
                )
                connection.execute("INSERT INTO diseases VALUES ('A000', '검사용 질환')")
            mapper = RawEmrPayloadMapper(SqliteReferenceLookup(database))
            context = mapper.map("patient-1", {
                "patient": {"patientId": "patient-1"},
                "medicineDtailList": [{"medCode": "100", "dosage": 1}],
                "diagnosisList": [{"diagnosisCode": "A000"}],
            })

        prescription = context.data["prescriptions"][0]
        self.assertEqual(prescription["med_name"], "참조 약품")
        self.assertEqual(prescription["reference_efficacy"], "참조 효능")
        self.assertEqual(prescription["reference_precautions"], "참조 주의사항")
        self.assertNotIn("reference_usage", prescription)
        self.assertEqual(context.data["diagnoses"], [{"code": "A000", "name_ko": "검사용 질환"}])


if __name__ == "__main__":
    unittest.main()


class PrescriptionDateTest(unittest.TestCase):
    """R-N22·D-44: 처방일은 EMR 변환에서 ``prescription_date`` 한 필드가 되고, 읽는 세 곳이 같게 판단한다."""

    SOURCES = ("prescriptionDate", "prescription_date", "startDate", "start_date", "orderDate", "order_date")

    def prescriptions(self, *items: dict) -> list[dict]:
        payload = {"data": {"patient": {"patientId": "pid-1"},
                            "medicineDtailList": [{"medCode": "111111111", "medName": "클래리정", **item} for item in items]}}
        return RawEmrPayloadMapper().map("pid-1", payload).data["prescriptions"]

    def readers(self, rows: list[dict]) -> tuple[bool, bool, bool]:
        """(프롬프트가 처방일 있음으로 둠, 문장 검증이 처방일 없는 약으로 보지 않음, 기록 블록이 처방일을 씀)."""
        from ax_g_ai.prompts.clinical import mark_undated_prescriptions
        from ax_g_ai.services.answer_review import record_notice
        from ax_g_ai.services.answer_verification import build_facts

        summary = {"prescriptions": rows}
        prompt_dated = "undated_prescriptions" not in mark_undated_prescriptions(summary)
        verifier_dated = build_facts(summary).undated_drugs == ()
        block_dated = "처방일 기록 없음" not in (record_notice(summary) or "")
        return prompt_dated, verifier_dated, block_dated

    def test_each_source_name_becomes_the_single_field_and_all_readers_agree(self) -> None:
        for source in self.SOURCES:
            with self.subTest(source=source):
                rows = self.prescriptions({source: "2026-09-01", "dosage": 500})
                self.assertEqual(rows[0]["prescription_date"], "2026-09-01")
                self.assertEqual([key for key in rows[0] if key in self.SOURCES], ["prescription_date"])
                self.assertEqual(self.readers(rows), (True, True, True))
        undated = self.prescriptions({"dosage": 500})
        self.assertNotIn("prescription_date", undated[0])
        self.assertEqual(self.readers(undated), (False, False, False))

    def test_the_first_non_blank_source_wins_and_other_dates_keep_their_names(self) -> None:
        row = self.prescriptions({"prescriptionDate": "", "startDate": "2026-09-02", "orderDate": "2026-09-01"})[0]
        self.assertEqual(row["prescription_date"], "2026-09-02")
        self.assertEqual(row["orderDate"], "2026-09-01")
        self.assertEqual(row["prescriptionDate"], "")
        self.assertNotIn("startDate", row)
        # A blank field already named prescription_date never shadows the chosen date.
        row = self.prescriptions({"prescription_date": "", "orderDate": "2026-09-01"})[0]
        self.assertEqual(row["prescription_date"], "2026-09-01")
        self.assertNotIn("orderDate", row)

    def test_field_order_is_kept_so_the_prompt_does_not_move(self) -> None:
        row = self.prescriptions({"route": "PO", "prescriptionDate": "2026-09-01", "instructions": "식후"})[0]
        keys = list(row)
        self.assertLess(keys.index("route"), keys.index("prescription_date"))
        self.assertLess(keys.index("prescription_date"), keys.index("instructions"))
