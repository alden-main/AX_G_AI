from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from ax_g_ai.errors import PatientContextNotReadyError
from ax_g_ai.runtime import create_runtime_app
from ax_g_ai.services.patient_context_store import PatientContextStore, PreparedRawEmrContext
from tests.sse import post_stream


def context() -> PreparedRawEmrContext:
    return PreparedRawEmrContext({"blood_sugar": [{"value": 120}]}, datetime.fromisoformat("2026-09-22T10:30:00+09:00"))


class PatientContextStoreTest(TestCase):
    def test_context_is_available_until_discarded(self) -> None:
        store = PatientContextStore()
        asyncio.run(store.put("patient-1", context()))

        self.assertEqual(asyncio.run(store.get("patient-1")), context())
        asyncio.run(store.discard("patient-1"))
        with self.assertRaises(PatientContextNotReadyError):
            asyncio.run(store.get("patient-1"))

    def test_expired_or_evicted_context_requires_a_new_prepare(self) -> None:
        expiring = PatientContextStore(ttl_seconds=0.01)
        asyncio.run(expiring.put("patient-1", context()))
        time.sleep(0.02)
        with self.assertRaises(PatientContextNotReadyError):
            asyncio.run(expiring.get("patient-1"))

        bounded = PatientContextStore(max_entries=1)
        asyncio.run(bounded.put("patient-1", context()))
        asyncio.run(bounded.put("patient-2", context()))
        with self.assertRaises(PatientContextNotReadyError):
            asyncio.run(bounded.get("patient-1"))
        self.assertEqual(asyncio.run(bounded.get("patient-2")), context())


class RuntimeAssemblyTest(TestCase):
    def test_invalid_configuration_fails_closed_without_calling_a_provider(self) -> None:
        for environment in (
            {},
            {"OPENAI_API_KEY": "test-key", "AX_G_REFERENCE_DATA_DB_PATH": "/nonexistent/reference.sqlite"},
            # R-N21: 예전 일반 사용자 배포 파일이 새 이미지를 띄워도 임상 API가 열리지 않는다.
            {"OPENAI_API_KEY": "test-key", "AX_G_API_PROFILE": "consumer"},
        ):
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                with self.assertLogs("uvicorn.error", level="WARNING") as logs:
                    client = TestClient(create_runtime_app())
                response = post_stream(client,
                    "/internal/v1/patient-context",
                    json={"patient_id": "patient-1", "emr_payload": {"patient": {"patientId": "patient-1"}}},
                )

            self.assertEqual(response.json()["code"], "AI_PROVIDER_UNAVAILABLE")
            self.assertTrue(any("runtime_configuration_invalid" in line for line in logs.output))
            self.assertFalse(any("test-key" in line for line in logs.output))
