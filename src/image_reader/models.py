"""Plain data objects passed between the reader, the UI and the output writers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ImageInfo:
    name: str
    format: str
    width: int
    height: int
    mode: str
    size_bytes: int | None = None

    @property
    def megapixels(self) -> float:
        return round(self.width * self.height / 1_000_000, 2)


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float | None = None  # 0..1, None when the engine does not report it


@dataclass(frozen=True)
class OCRResult:
    text: str
    engine: str
    lines: list[TextLine] = field(default_factory=list)
    model: str | None = None  # set when a vision model read the text

    @property
    def found(self) -> bool:
        return bool(self.text.strip())

    @property
    def mean_confidence(self) -> float | None:
        scores = [line.confidence for line in self.lines if line.confidence is not None]
        return round(sum(scores) / len(scores), 3) if scores else None


@dataclass(frozen=True)
class Description:
    text: str
    provider: str
    model: str
    detail: str


@dataclass
class ReadResult:
    """Everything read from one image. A failed step leaves its field empty and adds an error."""

    info: ImageInfo
    ocr: OCRResult | None = None
    description: Description | None = None
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["info"]["megapixels"] = self.info.megapixels
        if self.ocr is not None:
            data["ocr"]["mean_confidence"] = self.ocr.mean_confidence
        return data
