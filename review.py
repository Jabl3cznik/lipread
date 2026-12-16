"""A single pending dictation. No keyboard, profile or model dependencies."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Draft:
    choices: tuple[str, ...]
    clip: str | None
    unsure: bool
    index: int = 0

    @property
    def text(self):
        return self.choices[self.index]

    def next(self):
        return replace(self, index=(self.index + 1) % len(self.choices))

    def panel(self, again):
        title = "Check wording" if self.unsure else "Review"
        actions = ["F6 Type", "F5 Discard"]
        if len(self.choices) > 1:
            actions.append("F4 Next")
        if again:
            actions.append(f"{again} Retry")
        return [(f"{title}   {self.index + 1} / {len(self.choices)}", 0.55),
                (self.text, 0.8), ("    ".join(actions), 0.55)]
