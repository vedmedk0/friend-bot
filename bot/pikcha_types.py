from dataclasses import dataclass


@dataclass(frozen=True)
class PikchaImage:
    image_url: str
    context_url: str
