from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console, ConsoleOptions, RenderResult
from rich.text import Text


@dataclass
class ToolResult:
    success: bool
    title: str
    summary: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    raw: Optional[Any] = None

    def get(self, key: Any, default: Any = None) -> Any:
        if isinstance(self.raw, dict):
            return self.raw.get(key, default)

        return default

    def __getitem__(self, key: Any) -> Any:
        if isinstance(self.raw, dict):
            return self.raw[key]

        raise TypeError("ToolResult raw value is not subscriptable.")

    def __contains__(self, key: Any) -> bool:
        return isinstance(self.raw, dict) and key in self.raw

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        verbose = bool(getattr(console, "real_ppg_verbose", False))
        width = _rule_width(options)

        yield Text("=" * width)

        if self.title:
            yield Text(str(self.title))

        yield Text("=" * width)

        if self.summary and not self.metrics:
            yield from _section("Summary", {"Summary": self.summary}, verbose=verbose)

        yield from _render_mapping_sections("Summary", self.metrics, verbose=verbose)
        yield from _render_mapping_sections("Artifacts", self.artifacts, verbose=verbose)

        warnings_text = _list_text(self.warnings, verbose=verbose)
        if warnings_text:
            yield from _section("Warnings", warnings_text, verbose=verbose)

        recommendations_text = _list_text(self.recommendations, verbose=verbose)
        if recommendations_text:
            title = "Next Step" if len([item for item in self.recommendations if item is not None]) == 1 else "Recommendations"
            yield from _section(title, recommendations_text, verbose=verbose)


def _rule_width(options: ConsoleOptions) -> int:
    max_width = options.max_width or 60
    return max(40, min(max_width, 60))


def _label(value: Any) -> str:
    text = str(value).strip()

    if "_" in text:
        return text.replace("_", " ").title()

    return text


def _float_text(value: float) -> Text:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return Text(text)


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool, Path)) or value is None


def _format_value(value: Any, verbose: bool = False) -> Optional[str]:
    if value is None:
        return None

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, float):
        return _float_text(value).plain

    if isinstance(value, Path):
        return str(value if verbose else value.name)

    if isinstance(value, str) and not verbose and _looks_like_path(value):
        return Path(value).name

    return str(value)


def _render_mapping_sections(default_title: str, values: Dict[Any, Any], verbose: bool = False):
    scalar_values = {}
    deferred_sections = []

    for key, value in values.items():
        if value is None:
            continue

        if isinstance(value, dict):
            if all(_is_scalar(item) for item in value.values()):
                deferred_sections.append((_label(key), value))
            continue

        if isinstance(value, (list, tuple)):
            list_text = _list_text(list(value), verbose=verbose)
            if list_text:
                deferred_sections.append((_label(key), list_text))
            continue

        scalar_values[key] = value

    if scalar_values:
        yield from _section(default_title, scalar_values, verbose=verbose)

    for title, content in deferred_sections:
        yield from _section(title, content, verbose=verbose)


def _section(title: str, content: Any, verbose: bool = False):
    yield Text("")
    yield Text(str(title))
    yield Text("-" * len(str(title)))

    if isinstance(content, dict):
        lines = _key_value_lines(content, verbose=verbose)
        if lines:
            yield Text("\n".join(lines))
        return

    if isinstance(content, list):
        yield Text("\n".join(content))
        return

    if isinstance(content, str):
        yield Text(content)
        return

    formatted = _format_value(content, verbose=verbose)
    if formatted is not None:
        yield Text(formatted)


def _key_value_lines(values: Dict[Any, Any], verbose: bool = False) -> List[str]:
    rows = []

    for key, value in values.items():
        formatted_value = _format_value(value, verbose=verbose)
        if formatted_value is not None:
            rows.append((_label(key), formatted_value))

    if not rows:
        return []

    width = min(max(len(label) for label, _ in rows), 24)
    return [f"{label:<{width}} : {value}" for label, value in rows]


def _list_text(values: List[Any], verbose: bool = False) -> List[str]:
    cleaned = [value for value in values if value is not None]

    if not cleaned:
        return []

    visible = cleaned[:5]
    lines = []

    for value in visible:
        lines.append(str(_plain_value(value, verbose=verbose)))

    remaining = len(cleaned) - len(visible)

    if remaining > 0:
        lines.append(f"... (+{remaining} more)")

    return lines


def _plain_value(value: Any, verbose: bool = False) -> str:
    if value is None:
        return ""

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, float):
        return _float_text(value).plain

    if isinstance(value, Path):
        return str(value if verbose else value.name)

    if isinstance(value, str) and not verbose and _looks_like_path(value):
        return Path(value).name

    if isinstance(value, dict):
        return f"{len(value)} fields"

    if isinstance(value, (list, tuple)):
        return f"{len(value)} items"

    return str(value)


def _looks_like_path(value: str) -> bool:
    return "/" in value or "\\" in value
