"""R-N16: 일반 사용자 compose 구성의 네트워크·비밀값 경계를 파일에서 확인한다(Docker 없이)."""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML은 의존성 트리에 있지만 직접 의존성은 아니다
    yaml = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
CONSUMER_NETWORKS = {"consumer-ingress", "consumer-egress", "consumer-inference", "consumer-data"}
CLINICAL_NETWORKS = {"bridge-ai", "ai-provider-egress", "ai-inference", "ai-data", "model-download", "api-ingress"}


def load(name: str) -> dict:
    """Compose 파일을 읽는다. ``!override``·``!reset`` 태그는 값만 남긴다(병합 규칙은 검사하지 않는다)."""

    class ComposeLoader(yaml.SafeLoader):
        pass

    def untagged(loader: yaml.SafeLoader, _suffix: str, node: yaml.Node) -> object:
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node)
        return loader.construct_scalar(node)  # type: ignore[arg-type]

    ComposeLoader.add_multi_constructor("!", untagged)
    return yaml.load((ROOT / name).read_text(encoding="utf-8"), Loader=ComposeLoader)  # noqa: S506 - 위 SafeLoader 하위 클래스


@unittest.skipIf(yaml is None, "PyYAML not installed")
class ConsumerComposeTest(unittest.TestCase):
    def test_consumer_service_uses_only_its_own_networks_and_named_secrets(self) -> None:
        compose = load("compose.consumer.yaml")
        service = compose["services"]["ax-g-consumer"]
        self.assertEqual(set(service["networks"]), CONSUMER_NETWORKS)
        self.assertNotIn("env_file", service)
        environment = service["environment"]
        self.assertEqual(environment["AX_G_API_PROFILE"], "consumer")
        self.assertEqual(environment["AX_G_OCR_PROVIDER"], "${AX_G_OCR_PROVIDER:-openai}")
        flattened = str(service)
        for secret in ("REDIS_PASSWORD", "AX_G_PATIENT_CONTEXT_REDIS_URL", "redis://"):
            self.assertNotIn(secret, flattened)
        self.assertEqual(service["ports"], ["${AX_G_CONSUMER_BIND:-127.0.0.1}:${AX_G_CONSUMER_PORT:-8510}:8100"])
        networks = compose["networks"]
        self.assertEqual(set(networks), CONSUMER_NETWORKS)
        self.assertTrue(networks["consumer-inference"]["internal"] and networks["consumer-data"]["internal"])
        # 공유 서비스에는 consumer 네트워크만 더한다(기존 네트워크는 compose.yaml 그대로).
        self.assertEqual(compose["services"]["embedding"]["networks"], ["consumer-inference"])
        self.assertEqual(compose["services"]["postgres"]["networks"], ["consumer-data"])

    def test_clinical_services_never_join_a_consumer_network(self) -> None:
        for name in ("compose.yaml", "compose.redis.yaml", "compose.sglang.yaml", "compose.vllm.yaml", "compose.observability.yaml"):
            services = load(name).get("services", {})
            for service in ("ax-g-ai", "redis"):
                networks = set((services.get(service) or {}).get("networks") or ())
                with self.subTest(file=name, service=service):
                    self.assertFalse(networks & CONSUMER_NETWORKS)
        self.assertTrue(CLINICAL_NETWORKS >= set(load("compose.yaml")["networks"]))

    def test_engine_overlays_point_the_consumer_at_the_local_model_only(self) -> None:
        for engine in ("sglang", "vllm"):
            with self.subTest(engine=engine):
                services = load(f"compose.consumer.{engine}.yaml")["services"]
                consumer = services["ax-g-consumer"]
                self.assertEqual(consumer["environment"]["AI_PROVIDER"], "openai_compatible")
                self.assertEqual(consumer["environment"]["AI_BASE_URL"], f"http://{engine}:8000/v1")
                self.assertNotIn("networks", consumer)
                self.assertEqual(services[engine]["networks"], ["consumer-inference"])
                self.assertEqual(set(services), {"ax-g-consumer", engine})


if __name__ == "__main__":
    unittest.main()
