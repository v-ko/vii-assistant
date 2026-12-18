"""Platform-agnostic data models for visual perception, extraction, and gating."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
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


_REDDIT_POST_ID_RE = re.compile(
    r"(?:reddit\.com(?:/r/[A-Za-z0-9_]+)?/comments/|redd\.it/)([A-Za-z0-9]+)",
    re.IGNORECASE,
)
_FB_POST_ID_RE = re.compile(
    r"(?:/posts/|/permalink/|story_fbid=)(pfbid[A-Za-z0-9]+|\d+)",
    re.IGNORECASE,
)
_X_POST_ID_RE = re.compile(r"/status/(\d+)", re.IGNORECASE)
_YT_POST_ID_RE = re.compile(r"(?:[?&]v=|youtu\.be/)([A-Za-z0-9_-]{11})")
_AD_LABEL_RE = re.compile(
    r"^\s*(?:ad|promoted|sponsored)(?:\s*[·•|-].*)?$", re.IGNORECASE
)
_REL_TIME_RE = re.compile(
    r"(?P<num>\d+)\s*"
    r"(?P<unit>s|sec|secs|second|seconds|m|min|mins|minute|minutes|"
    r"h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks|"
    r"mo|mos|month|months|y|yr|yrs|year|years)\.?\s*(?:ago)?\b",
    re.IGNORECASE,
)
_VOTE_NUM_RE = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*([kmb])?\s*$", re.IGNORECASE)


def normalize_for_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip()


def extract_post_id_from_url(url: str, platform: str = "") -> str:
    """Extract a canonical platform post ID from a permalink URL (empty if unknown)."""
    clean = (url or "").strip()
    if not clean:
        return ""
    plat = platform.strip().lower()
    if plat == "reddit" or "reddit.com" in clean.lower() or "redd.it" in clean.lower():
        m = _REDDIT_POST_ID_RE.search(clean)
        if m:
            return m.group(1).lower()
    if plat == "facebook" or "facebook.com" in clean.lower():
        m = _FB_POST_ID_RE.search(clean)
        if m:
            return m.group(1)
    if (
        plat in ("x", "twitter")
        or "x.com" in clean.lower()
        or "twitter.com" in clean.lower()
    ):
        m = _X_POST_ID_RE.search(clean)
        if m:
            return m.group(1)
    if (
        plat == "youtube"
        or "youtube.com" in clean.lower()
        or "youtu.be" in clean.lower()
    ):
        m = _YT_POST_ID_RE.search(clean)
        if m:
            return m.group(1)
    return ""


def is_ad_label_text(text: str) -> bool:
    return bool(text and _AD_LABEL_RE.match(text.strip()))


def parse_relative_posted_at(
    timestamp_text: str, *, now: datetime | None = None
) -> str:
    """Resolve a scraped relative post time (e.g. '5 hr. ago') into UTC ISO-8601."""
    raw = (timestamp_text or "").strip()
    if not raw or is_ad_label_text(raw):
        return ""
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    # Strip leading '+' artifacts or trailing '· Join' suffixes
    cleaned = re.sub(r"^[+•·\-\s]+", "", raw)
    cleaned = re.split(r"[·•|]", cleaned, maxsplit=1)[0].strip()
    low = cleaned.lower()
    if low in ("just now", "now", "moments ago"):
        return ref.replace(microsecond=0).isoformat()
    if low == "yesterday":
        return (ref - timedelta(days=1)).replace(microsecond=0).isoformat()

    m = _REL_TIME_RE.search(cleaned)
    if not m:
        return ""
    n = int(m.group("num"))
    unit = m.group("unit").lower()
    if unit.startswith("s"):
        delta = timedelta(seconds=n)
    elif unit in ("m", "min", "mins", "minute", "minutes"):
        delta = timedelta(minutes=n)
    elif unit.startswith("h"):
        delta = timedelta(hours=n)
    elif unit.startswith("d"):
        delta = timedelta(days=n)
    elif unit.startswith("w"):
        delta = timedelta(weeks=n)
    elif unit.startswith("mo"):
        delta = timedelta(days=n * 30)
    elif unit.startswith("y"):
        delta = timedelta(days=n * 365)
    else:
        return ""
    return (ref - delta).replace(microsecond=0).isoformat()


def parse_vote_count(raw: Any) -> tuple[str, int | None]:
    """Normalize a scraped vote label (e.g. '1.4k', '42', 'Vote') to (label, int|None)."""
    if raw is None or isinstance(raw, bool):
        return "", None
    if isinstance(raw, (int, float)):
        val = int(round(raw))
        return str(val), val
    text = str(raw).strip()
    if not text or text.lower() in (
        "vote",
        "votes",
        "hidden",
        "none",
        "null",
        "•",
        "-",
    ):
        return "", None
    # Handle comma-grouped integers like "1,234"
    compact = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    m = _VOTE_NUM_RE.match(compact)
    if not m:
        return "", None
    num = float(m.group(1).replace(",", "."))
    suffix = (m.group(2) or "").lower()
    mult = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[suffix]
    return text, int(round(num * mult))


def compute_post_key(
    author: str,
    title: str,
    body_text: str,
    *,
    platform: str = "",
    post_id: str = "",
) -> str:
    """Stable post identifier: prefers platform post_id from URL, else content hash."""
    if post_id:
        prefix = platform.strip().lower() or "post"
        return f"{prefix}:{post_id.strip()}"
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
    post_id: str = ""
    posted_at: str = ""
    is_ad: bool = False
    vote_count: str = ""
    vote_count_num: int | None = None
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


@dataclass(frozen=True)
class FrameAction:
    """Typed single-step steering decision emitted by the Row B VLM Frame Planner."""

    action: str  # extract | scroll | click | press_key | done
    bbox_0_1000: tuple[int, int, int, int] | None = None
    direction: str = "down"  # down | up
    fraction: float = 0.40
    anchor_y_0_1000: int | None = None
    target_y_0_1000: int | None = None
    point_0_1000: tuple[int, int] | None = None
    key: str = ""
    reason: str = ""
    raw_response: str = ""
    parse_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "bbox": list(self.bbox_0_1000) if self.bbox_0_1000 else None,
            "direction": self.direction,
            "fraction": round(self.fraction, 3),
            "anchor_y": self.anchor_y_0_1000,
            "target_y": self.target_y_0_1000,
            "point": list(self.point_0_1000) if self.point_0_1000 else None,
            "key": self.key,
            "reason": self.reason,
            "parse_ok": self.parse_ok,
        }


@dataclass
class CompactMemoryState:
    """~180-token rolling text & spatial memory for conservative 1-frame VLM steering."""

    goal: str
    target_posts: int
    collected_count: int = 0
    recent_posts: list[dict[str, str]] = field(default_factory=list)
    extracted_bboxes_this_frame: list[list[int]] = field(default_factory=list)
    already_read_above_y_0_1000: int | None = None
    last_scroll_shift_0_1000: int | None = None
    last_action: str = "open_url"
    last_outcome: str = "Feed loaded and settled."
    last_scroll_dy_px: float | None = None
    stall_warning: str = ""
    supervisor_hint: str = ""
    max_recent: int = 5

    def record_extracted_post(
        self,
        post: ExtractedPost,
        *,
        bbox_0_1000: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.collected_count += 1
        bb = list(bbox_0_1000 or post.post_bbox_0_1000)
        if bb and len(bb) == 4:
            self.extracted_bboxes_this_frame.append(bb)
        title_snippet = (
            (post.title or post.body_text or "")[:64].replace("\n", " ").strip()
        )
        self.recent_posts.append(
            {
                "id": post.post_id or post.post_key[:10],
                "author": (post.author or "")[:28],
                "title": title_snippet,
                "is_ad": "ad" if post.is_ad else "post",
            }
        )
        if len(self.recent_posts) > self.max_recent:
            self.recent_posts = self.recent_posts[-self.max_recent :]

    def apply_scroll_shift(self, dy_px: float, frame_height_px: int) -> None:
        """Project consumed y-region across a measured OpenCV scroll into the new frame."""
        shift_0_1000 = (
            int(round((dy_px / float(max(1, frame_height_px))) * 1000.0))
            if frame_height_px > 0
            else 0
        )
        self.last_scroll_dy_px = dy_px
        self.last_scroll_shift_0_1000 = shift_0_1000
        prev_bottoms = [b[3] for b in self.extracted_bboxes_this_frame if len(b) == 4]
        if self.already_read_above_y_0_1000 is not None:
            prev_bottoms.append(self.already_read_above_y_0_1000)
        if prev_bottoms:
            shifted = max(prev_bottoms) - shift_0_1000
            self.already_read_above_y_0_1000 = (
                max(0, min(1000, shifted)) if shifted > 70 else None
            )
        else:
            self.already_read_above_y_0_1000 = None
        self.extracted_bboxes_this_frame = []

    def render_prompt_block(self, max_chars: int = 1100) -> str:
        header = [
            "COMPACT MEMORY STATE (1-frame steering — 0..1000 vertical grid):",
            f"- Goal: {self.goal} ({self.collected_count}/{self.target_posts} collected)",
            f"- Last action: {self.last_action} -> {self.last_outcome}",
        ]
        if self.last_scroll_dy_px is not None:
            sh = self.last_scroll_shift_0_1000 or 0
            header.append(
                f"- Last measured scroll: dy_px={self.last_scroll_dy_px:+.0f}px "
                f"(content shifted {sh:+d} grid units upward)"
            )
        if self.extracted_bboxes_this_frame:
            bb_txt = ", ".join(str(b) for b in self.extracted_bboxes_this_frame)
            header.append(
                f"- Already extracted on THIS screenshot (do NOT re-extract): {bb_txt}"
            )
        if self.already_read_above_y_0_1000 is not None:
            header.append(
                f"- Prior-frame content above y≈{self.already_read_above_y_0_1000} "
                "was already read (skip partial tails above it)."
            )

        # High-priority recovery lines are NEVER truncated.
        priority: list[str] = []
        if self.stall_warning:
            priority.append(f"- STALL WARNING: {self.stall_warning}")
        if self.supervisor_hint:
            priority.append(f"- SUPERVISOR HINT: {self.supervisor_hint}")

        # Trim older recent_posts first so priority guidance stays completely intact.
        recent_line = "- Recently extracted: none yet"
        if self.recent_posts:
            fixed_len = sum(len(s) + 1 for s in header + priority)
            avail = max(80, max_chars - fixed_len - 25)
            items = [
                f"[{p['is_ad']}:{p['id']}] {p['author']} - {p['title']}"
                for p in self.recent_posts
            ]
            kept: list[str] = []
            used = 0
            for item in reversed(items):
                add_len = len(item) + (2 if kept else 0)
                if kept and used + add_len > avail:
                    break
                kept.append(item)
                used += add_len
            kept.reverse()
            recent_line = f"- Recently extracted: {'; '.join(kept)}"

        return "\n".join(header + [recent_line] + priority)
