from pathlib import Path

import pytest

from scripts.generate_sbom import create_bom


@pytest.mark.parametrize("direct_only", [False, True])
def test_cycle_back_to_application_reuses_root_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    direct_only: bool,
) -> None:
    for name, dependency in [
        ("demo_app", "demo-reader"),
        ("demo_reader", "Demo.App"),
    ]:
        dist = tmp_path / f"{name}-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.3\nName: {name}\nVersion: 1.0\n"
            f"Requires-Dist: {dependency}\n\n",
            encoding="utf-8",
        )
    monkeypatch.syspath_prepend(str(tmp_path))

    bom = create_bom("demo-app", direct_only=direct_only)
    app = bom["metadata"]["component"]["bom-ref"]
    reader = "pkg:pypi/demo-reader@1.0"
    assert [item["bom-ref"] for item in bom["components"]] == [reader]
    assert bom["dependencies"] == [
        {"ref": app, "dependsOn": [reader]},
        {"ref": reader, "dependsOn": [app]},
    ]
