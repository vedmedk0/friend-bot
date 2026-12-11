from pathlib import Path

import pytest

from bot.persona import (
    PersonaNotFoundError,
    PersonaRegistry,
    PersonaValidationError,
)


def test_real_personas() -> None:
    registry = PersonaRegistry(Path("personas"))
    assert registry.available_slugs() == ["cynic", "default"]
    assert registry.current.slug == "default"
    assert registry.set_active("cynic").name == "Riku"
    assert registry.current.name == "Riku"


def test_unknown_persona(tmp_path: Path) -> None:
    personas = tmp_path / "personas"
    personas.mkdir()
    (personas / "default.yaml").write_text("slug: default\nname: Mika\nbackstory: test\n")
    registry = PersonaRegistry(personas)
    with pytest.raises(PersonaNotFoundError):
        registry.set_active("unknown")


def test_broken_yaml(tmp_path: Path) -> None:
    personas = tmp_path / "personas"
    personas.mkdir()
    (personas / "default.yaml").write_text("slug: default\nname: [broken\n")
    with pytest.raises(PersonaValidationError):
        PersonaRegistry(personas)


def test_mismatched_slug(tmp_path: Path) -> None:
    personas = tmp_path / "personas"
    personas.mkdir()
    (personas / "default.yaml").write_text(
        "slug: other\nname: Mika\nbackstory: test\n"
    )
    with pytest.raises(PersonaValidationError):
        PersonaRegistry(personas)


def test_reload_preserves_active_and_updates_backstory(tmp_path: Path) -> None:
    personas = tmp_path / "personas"
    personas.mkdir()
    default = personas / "default.yaml"
    cynic = personas / "cynic.yaml"
    default.write_text("slug: default\nname: Mika\nbackstory: old\n")
    cynic.write_text("slug: cynic\nname: Riku\nbackstory: cynic text\n")

    registry = PersonaRegistry(personas)
    registry.set_active("cynic")
    cynic.write_text("slug: cynic\nname: Riku\nbackstory: updated\n")
    registry.reload()

    assert registry.current.slug == "cynic"
    assert registry.current.backstory == "updated"


def test_chat_overrides_are_isolated_and_pruned_on_reload(tmp_path: Path) -> None:
    personas = tmp_path / "personas"
    personas.mkdir()
    (personas / "default.yaml").write_text("slug: default\nname: Mika\nbackstory: test\n")
    (personas / "cynic.yaml").write_text("slug: cynic\nname: Riku\nbackstory: test\n")
    registry = PersonaRegistry(personas)

    registry.set_for_chat(-1001, "cynic")
    assert registry.get_for_chat(-1001).slug == "cynic"
    assert registry.get_for_chat(-1002).slug == "default"

    (personas / "cynic.yaml").unlink()
    registry.reload()
    assert registry.get_for_chat(-1001).slug == "default"
