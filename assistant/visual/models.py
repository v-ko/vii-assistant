"""Platform-agnostic data models for visual perception, extraction, and gating."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from PIL import Image


class PageState(str, Enum):
    """Classified visual state of a browser viewport."""

    FEED_READY = "feed_ready"
    MODAL_POPUP = "modal_popup"
    LOADING = "loading"
    LOGIN_REQUIRED = "login_required"
    CAPTCHA_OR_BOT_CHECK = "captcha_or_bot_check"
    NETWORK_ERROR = "network_error"
    END_OF_FEED = "end_of_feed"
    UNKNOWN = "unknown"


# Fail-closed safety policy: ONLY these positively recognized states authorize
# synthetic click/scroll/type dispatch. Everything else pauses & alerts human.
ACTIONABLE_STATES: frozenset[PageState] = frozenset(
    {PageState.FEED_READY, PageState.MODAL_POPUP}
)
HUMAN_REQUIRED_STATES: frozenset[PageState] = frozenset(
    {PageState.CAPTCHA_OR_BOT_CHECK, PageState.LOGIN_REQUIRED}
)


@dataclass(frozen=True)
class CapturedFrame:
    """Single purely-visual viewport capture with explicit raw vs logical geometry."""

    png_bytes: bytes
    raw_width: int
    raw_height: int
    logical_width: int
    logical_height: int
    dpr: float
    timestamp: float
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.sha256:
            object.__setattr__(
                self, "sha256", hashlib.sha256(self.png_bytes).hexdigest()
            )

    def to_pil(self) -> Image.Image:
        return Image.open(io.BytesIO(self.png_bytes)).convert("RGB")

    def grid_0_1000_to_raw_bbox(
        self, bbox: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        """Map a 0..1000 normalized xyxy bbox into raw capture pixel coordinates."""
        x1, y1, x2, y2 = bbox
        rx1 = max(0, min(self.raw_width, round(x1 / 1000.0 * self.raw_width)))
        ry1 = max(0, min(self.raw_height, round(y1 / 1000.0 * self.raw_height)))
        rx2 = max(rx1 + 1, min(self.raw_width, round(x2 / 1000.0 * self.raw_width)))
        ry2 = max(ry1 + 1, min(self.raw_height, round(y2 / 1000.0 * self.raw_height)))
        return (rx1, ry1, rx2, ry2)

    def grid_0_1000_to_logical_point(self, x: int, y: int) -> tuple[int, int]:
        """Map a 0..1000 normalized point into logical viewport coordinates (for Qt input)."""
        lx = max(0, min(self.logical_width - 1, round(x / 1000.0 * self.logical_width)))
        ly = max(
            0, min(self.logical_height - 1, round(y / 1000.0 * self.logical_height))
        )
        return (lx, ly)

    def raw_y_to_logical_y(self, raw_y: float) -> float:
        if self.raw_height <= 0:
            return raw_y
        return raw_y * (self.logical_height / float(self.raw_height))


@dataclass
class PageStateAssessment:
    state: PageState
    confidence: float
    reason: str
    suggested_action_bbox: tuple[int, int, int, int] | None = None
    frame_sha256: str = ""
    assessed_at: float = 0.0
    raw_response: str = ""
    parse_ok: bool = True

    def is_actionable(self, *, min_confidence: float = 0.55) -> bool:
        return (
            self.parse_ok
            and self.state in ACTIONABLE_STATES
            and self.confidence >= min_confidence
        )

    def requires_human(self) -> bool:
        return self.state in HUMAN_REQUIRED_STATES or not self.parse_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "confidence": self.confidence,
            "reason": self.reason,
            "suggested_action_bbox": (
                list(self.suggested_action_bbox) if self.suggested_action_bbox else None
            ),
            "frame_sha256": self.frame_sha256,
            "assessed_at": self.assessed_at,
            "parse_ok": self.parse_ok,
        }


@dataclass
class DetectedPostRegion:
    bbox_0_1000: tuple[int, int, int, int]
    completeness: str = "complete"  # complete | clipped_top | clipped_bottom | partial
    media_bboxes_0_1000: list[tuple[int, int, int, int]] = field(default_factory=list)
    brief_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_0_1000": list(self.bbox_0_1000),
            "completeness": self.completeness,
            "media_bboxes_0_1000": [list(b) for b in self.media_bboxes_0_1000],
            "brief_hint": self.brief_hint,
        }


@dataclass
class MediaCrop:
    bbox_0_1000: tuple[int, int, int, int]
    pixel_bbox: tuple[int, int, int, int]
    blob_path: str
    sha256: str
    width: int
    height: int
    mime: str = "image/png"
    caption: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_for_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip()


def compute_post_key(author: str, title: str, body_text: str) -> str:
    """Stable content-based fingerprint for cross-scroll deduplication."""
    norm_author = normalize_for_key(author)[:64]
    norm_body = normalize_for_key(f"{title} {body_text}")[:180]
    raw = f"{norm_author}|{norm_body}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


@dataclass
class ExtractedPost:
    post_key: str
    platform: str
    source_name: str
    author: str
    timestamp_text: str
    title: str
    body_text: str
    url: str = ""
    media_crops: list[MediaCrop] = field(default_factory=list)
    post_bbox_0_1000: tuple[int, int, int, int] = (0, 0, 1000, 1000)
    screenshot_sha256: str = ""
    screenshot_blob_path: str = ""
    confidence: float = 1.0
    extra: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["post_bbox_0_1000"] = list(self.post_bbox_0_1000)
        return d


@dataclass(frozen=True)
class ScrollEstimate:
    """Result of purely-visual multi-band displacement estimation."""

    dy_px: float  # positive means page scrolled down (content moved UP on screen)
    confidence: float
    status: str  # moved | stationary | uncertain
    band_agreement: int
    bands_tested: int
    peak_margin: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
