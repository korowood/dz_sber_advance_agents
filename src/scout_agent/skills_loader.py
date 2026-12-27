"""Загрузка версионируемого навыка из каталога SKILL.md."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    """Предметная инструкция и путь к её справочным материалам."""

    name: str
    description: str
    version: str
    body: str
    root: Path

    def reference(self, filename: str) -> str:
        """Читает файл из references/. Другие каталоги навыка недоступны."""
        path = (self.root / "references" / filename).resolve()
        allowed = (self.root / "references").resolve()
        if path.parent != allowed or not path.is_file():
            raise FileNotFoundError(filename)
        return path.read_text(encoding="utf-8")


def _frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise ValueError("у SKILL.md нет frontmatter")
    end = text.find("\n---", 3)
    if end < 0:
        raise ValueError("frontmatter SKILL.md не закрыт")
    raw = text[3:end].strip().splitlines()
    body = text[end + 4 :].strip()
    fields: dict[str, str] = {}
    index = 0
    while index < len(raw):
        line = raw[index].strip()
        index += 1
        if not line or line.startswith("#"):
            continue
        if line == "metadata:":
            if index >= len(raw) or "version:" not in raw[index]:
                raise ValueError("в metadata нет version")
            fields["version"] = raw[index].split(":", 1)[1].strip().strip("\"'")
            index += 1
            continue
        if ":" not in line:
            raise ValueError(f"непонятная строка навыка: {line}")
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip().strip("\"'")
    return fields, body


def load_skill(root: Path) -> Skill:
    """Читает SKILL.md и проверяет имя, описание и версию."""
    text = (root / "SKILL.md").read_text(encoding="utf-8")
    fields, body = _frontmatter(text)
    name = fields.get("name", "")
    description = fields.get("description", "")
    version = fields.get("version", "")
    if not name or not description or not version:
        raise ValueError("навык должен содержать name, description и metadata.version")
    return Skill(name=name, description=description, version=version, body=body, root=root)
