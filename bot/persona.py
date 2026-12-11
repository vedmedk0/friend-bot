from pathlib import Path

import yaml
from pydantic import ValidationError

from bot.contracts import PersonaConfig


class PersonaError(Exception):
    pass


class PersonaNotFoundError(PersonaError):
    pass


class PersonaValidationError(PersonaError):
    pass


class PersonaRegistry:
    def __init__(self, personas_dir: Path, default_slug: str = "default") -> None:
        self.personas_dir = personas_dir
        self.default_slug = default_slug
        self._personas: dict[str, PersonaConfig] = {}
        self._active_slug = ""
        self._chat_overrides: dict[int, str] = {}
        self.reload()

    @property
    def current(self) -> PersonaConfig:
        return self._personas[self._active_slug]

    def available_slugs(self) -> list[str]:
        return sorted(self._personas)

    def get(self, slug: str) -> PersonaConfig:
        if slug not in self._personas:
            raise PersonaNotFoundError(f"persona not found: {slug}")
        return self._personas[slug]

    def set_active(self, slug: str) -> PersonaConfig:
        if slug not in self._personas:
            return self._raise_not_found(slug)
        self._active_slug = slug
        return self._personas[slug]

    def get_for_chat(self, chat_id: int) -> PersonaConfig:
        slug = self._chat_overrides.get(chat_id, self._active_slug)
        return self._personas.get(slug, self._personas[self._active_slug])

    def set_for_chat(self, chat_id: int, slug: str) -> PersonaConfig:
        if slug not in self._personas:
            return self._raise_not_found(slug)
        self._chat_overrides[chat_id] = slug
        return self._personas[slug]

    def _raise_not_found(self, slug: str) -> PersonaConfig:
        raise PersonaNotFoundError(f"persona not found: {slug}")

    def reload(self) -> None:
        if not self.personas_dir.exists():
            raise PersonaNotFoundError(f"personas directory not found: {self.personas_dir}")

        paths = sorted(
            [*self.personas_dir.glob("*.yaml"), *self.personas_dir.glob("*.yml")]
        )
        if not paths:
            raise PersonaNotFoundError(f"no YAML personas found in {self.personas_dir}")

        loaded: dict[str, PersonaConfig] = {}
        for path in paths:
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as exc:
                raise PersonaValidationError(f"malformed YAML: {path}") from exc
            if not isinstance(data, dict):
                raise PersonaValidationError(f"invalid persona data: {path}")

            if "slug" not in data:
                data["slug"] = path.stem
            elif data["slug"] != path.stem:
                raise PersonaValidationError(
                    f"persona slug mismatch in {path}: {data['slug']} != {path.stem}"
                )
            try:
                persona = PersonaConfig.model_validate(data)
            except ValidationError as exc:
                raise PersonaValidationError(f"invalid persona: {path}") from exc
            loaded[persona.slug] = persona

        if self.default_slug not in loaded:
            raise PersonaNotFoundError(f"default persona not found: {self.default_slug}")

        active = self._active_slug if self._active_slug in loaded else self.default_slug
        self._personas = loaded
        self._active_slug = active
        self._chat_overrides = {
            cid: slug for cid, slug in self._chat_overrides.items() if slug in loaded
        }
