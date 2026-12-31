from __future__ import annotations

from email.message import Message

import pytest

from scripts import generate_sbom


class FakeDistribution:
    def __init__(self, name: str, version: str, requires: tuple[str, ...] = ()):
        self.metadata = Message()
        self.metadata["Name"] = name
        self.version = version
        self.requires = list(requires)


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """app -> leaf, framework -> helper"""
    packages = {
        "app": FakeDistribution("app", "1.0", ("framework", "leaf")),
        "framework": FakeDistribution("framework", "2.0", ("helper",)),
        "helper": FakeDistribution("helper", "3.0"),
        "leaf": FakeDistribution("leaf", "4.0"),
    }
    monkeypatch.setattr(
        generate_sbom.metadata,
        "distribution",
        lambda name: packages[name],
    )


def test_direct_only_marks_missing_requirements_incomplete(
    installed: None,
) -> None:
    bom = generate_sbom.create_bom("app", direct_only=True)
    framework, leaf = "pkg:pypi/framework@2.0", "pkg:pypi/leaf@4.0"

    assert bom["dependencies"] == [
        {"ref": "pkg:pypi/app@1.0", "dependsOn": [framework, leaf]},
        {"ref": leaf, "dependsOn": []},
    ]
    assert bom["compositions"] == [
        {"aggregate": "incomplete", "dependencies": [framework]},
    ]


def test_transitive_graph_keeps_leaf_packages_empty(installed: None) -> None:
    bom = generate_sbom.create_bom("app", direct_only=False)
    graph = {entry["ref"]: entry["dependsOn"] for entry in bom["dependencies"]}

    assert graph["pkg:pypi/framework@2.0"] == ["pkg:pypi/helper@3.0"]
    assert graph["pkg:pypi/helper@3.0"] == []
    assert "compositions" not in bom
