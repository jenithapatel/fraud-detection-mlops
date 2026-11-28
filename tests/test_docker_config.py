"""Guards for the Docker setup of the inference API (docker/ and docker-compose.yml).

Docker can't run inside the unit-test job, so these tests read the files instead and
check the properties the compose stack relies on to start reliably.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "docker" / "Dockerfile").read_text()
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text())


def test_api_image_runs_as_non_root():
    users = [line.split()[1] for line in DOCKERFILE.splitlines() if line.startswith("USER ")]
    assert users, "Dockerfile should switch to an unprivileged USER"
    assert users[-1] != "root"


def test_api_image_has_healthcheck_on_health_endpoint():
    assert "HEALTHCHECK" in DOCKERFILE
    assert "localhost:8000/health" in DOCKERFILE


def test_api_waits_for_healthy_mlflow():
    depends = COMPOSE["services"]["api"]["depends_on"]
    assert depends["mlflow"]["condition"] == "service_healthy"


def test_api_and_mlflow_have_healthchecks():
    for name in ("api", "mlflow"):
        assert "healthcheck" in COMPOSE["services"][name], f"{name} needs a healthcheck"
