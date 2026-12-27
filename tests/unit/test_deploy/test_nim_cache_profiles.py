# SPDX-License-Identifier: Apache-2.0
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[3] / "deploy/helm/nvidia-blueprint-rag"


@pytest.mark.skipif(not shutil.which("helm"), reason="requires Helm")
@pytest.mark.parametrize("profiles", [None, [], ["a" * 64], ["a" * 64, "b" * 64]])
def test_retrieval_cache_profiles(tmp_path: Path, profiles: list[str] | None) -> None:
    # Render the real templates without fetching the unrelated NGC subcharts.
    (tmp_path / "Chart.yaml").write_text("apiVersion: v2\nname: test\nversion: 1.0.0\n")
    templates = tmp_path / "templates"
    templates.mkdir()
    for name in ("embedding", "reranking", "vlm-embed", "vlm-reranker"):
        shutil.copy(CHART / "templates" / f"{name}-nim.yaml", templates)

    values = yaml.safe_load((CHART / "values.yaml").read_text())
    for kind in ("embed", "rerank"):
        for suffix in ("", "-vl"):
            config = values["nimOperator"][f"nvidia-nim-llama-nemotron-{kind}{suffix}-1b-v2"]
            config["enabled"] = True
            if profiles is not None:
                config["model"] = {"profiles": profiles}
    rendered = subprocess.check_output(
        ["helm", "template", "test", str(tmp_path), "--api-versions", "apps.nvidia.com/v1alpha1", "-f", "-"],
        input=yaml.safe_dump(values),
        text=True,
    )
    caches = [doc for doc in yaml.safe_load_all(rendered) if doc["kind"] == "NIMCache"]
    assert len(caches) == 4
    for cache in caches:
        ngc = cache["spec"]["source"]["ngc"]
        if profiles:
            assert ngc["model"]["profiles"] == profiles
        else:
            assert "model" not in ngc
