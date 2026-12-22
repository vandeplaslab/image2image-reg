"""Report the quality of the registrations of many projects on one page."""

from __future__ import annotations

import base64
import csv
import glob
import typing as ty
from collections import Counter
from html import escape
from pathlib import Path

from koyo.typing import PathLike
from loguru import logger

from image2image_reg.elastix.quality import RegistrationQuality, describe_quality
from image2image_reg.workflows.elastix import ElastixReg

ReportStatus = ty.Literal["error", "fail", "not registered", "not measured", "warn", "pass"]
# what needs attention comes first
STATUSES: tuple[ReportStatus, ...] = ty.get_args(ReportStatus)
MEASURES = (
    "tissue_iou_start",
    "tissue_iou",
    "nmi_start",
    "nmi",
    "nmi_peak",
    "scale",
    "anisotropy",
    "folded_fraction",
    "jacobian_std",
)
# longest side, in pixels, of the images in the page
OVERLAY_SIZE = 720
ZOOM_SIZE = 720

_STYLE = """
:root { color-scheme: light; }
body { margin: 2rem auto; max-width: 75rem; padding: 0 1rem; font: 1rem/1.5 system-ui, sans-serif; color: #1c1c1c; }
h1 { font-size: 1.5rem; }
h2 { font-size: 1.125rem; margin: 0; }
section { border-top: 1px solid #b5b5b5; padding: 1.25rem 0; }
table { border-collapse: collapse; margin: 0.75rem 0; }
th, td { text-align: left; padding: 0.25rem 1.25rem 0.25rem 0; vertical-align: top; }
td.number { text-align: right; font-variant-numeric: tabular-nums; }
.path { color: #555; overflow-wrap: anywhere; }
.status { font-weight: 600; }
.error, .fail { color: #a11212; }
.warn, .not-registered, .not-measured { color: #7a4d00; }
.pass { color: #1a6330; }
.images { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: flex-start; }
.images img { display: block; max-width: 100%; height: auto; }
"""


class ReportRow(ty.TypedDict):
    """Quality of one registration of a project."""

    project: Path
    # empty when the project could not be read or has no registration paths
    source: str
    target: str
    status: ReportStatus
    reasons: list[str]
    quality: RegistrationQuality | None


def collect_quality(paths: ty.Iterable[PathLike]) -> list[ReportRow]:
    """Return the quality of every registration of the projects, as stored when they were registered, worst first.

    Registrations that are missing are included, as are those whose images or settings changed since they were
    registered (both with the status "not registered") and projects that cannot be read (with the status "error").
    """
    rows: list[ReportRow] = []

    def _add(source: str, target: str, status: ReportStatus, reasons: list[str], quality: ty.Any = None) -> None:
        rows.append(
            ReportRow(project=path, source=source, target=target, status=status, reasons=reasons, quality=quality)
        )

    for path in map(Path, paths):
        try:
            config = ElastixReg.read_config(path)
            qualities = {(source, target): quality for source, target, quality in ElastixReg.read_quality(path)}
            edges = [
                (edge["source"], edge.get("through") or edge["target"])
                for edge in (config.get("registration_paths") or {}).values()
            ]
        except Exception as exc:  # noqa: BLE001 - report every other project
            logger.error(f"Could not read '{path}': {exc}")
            _add("", "", "error", [f"The project could not be read: {exc}"])
            continue
        outdated, unchecked = set(), []
        if qualities:
            try:
                outdated = ElastixReg.from_path(path, on_error="ignore", quick=True).find_outdated_registrations()
            except Exception as exc:  # noqa: BLE001 - e.g. a mask that is not available on this computer
                logger.warning(f"Could not check whether '{path}' changed since it was registered: {exc}")
                unchecked = [f"Could not check whether the project changed since it was registered: {exc}"]
        if not edges:
            _add("", "", "error", ["The project has no registration paths."])
        for source, target in edges:
            if (source, target) not in qualities:
                _add(
                    source, target, "not registered", ["This path has not been registered, or its registration failed."]
                )
            elif source in outdated:
                _add(source, target, "not registered", ["Its images or settings changed since it was registered."])
            elif (quality := qualities[source, target]) is None:
                _add(source, target, "not measured", ["Run 'i2reg elastix quality' to measure it.", *unchecked])
            else:
                _add(source, target, quality["status"], [*quality["reasons"], *unchecked], quality)
    return sorted(
        rows,
        # the lowest overlap first among those with the same status; the sort keeps the order of the projects otherwise
        key=lambda row: (STATUSES.index(row["status"]), ((row["quality"] or {}).get("tissue_iou") or 0.0)),
    )


def _image_html(path: Path, size: int, label: str) -> str:
    """Return a reduced copy of an image, stored in the page and linked to the file."""
    import cv2
    import numpy as np

    # read the bytes first, as OpenCV cannot open every path on Windows
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return ""
    scale = size / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    data = base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
    height, width = image.shape[:2]
    return (
        f'<a href="{escape(path.resolve().as_uri())}"><img src="data:image/jpeg;base64,{data}" width="{width}"'
        f' height="{height}" alt="{escape(label)}"></a>'
    )


def _measures_html(quality: RegistrationQuality) -> str:
    """Return a table of the measures of a registration."""

    def _number(value: float | None) -> str:
        return "" if value is None else f"{value:.3f}"

    rows = "".join(
        f'<tr><td>{escape(row["name"])}</td><td class="number">{_number(row["before"])}</td>'
        f'<td class="number">{_number(row["after"])}</td><td>{escape(row["interpretation"])}</td></tr>'
        for row in describe_quality(quality)
    )
    return f"<table><tr><th>Measure</th><th>Before</th><th>After</th><th>Meaning</th></tr>{rows}</table>"


def _row_html(row: ReportRow) -> str:
    """Return the section of a registration, with its overlay and zoomed-in crops."""
    title = row["project"].stem
    images = []
    if row["source"]:
        title += f": {row['source']} to {row['target']}"
        # the previews show the source on its final target, also when it is registered through another image
        source = glob.escape(row["source"])
        overlap = row["project"] / "Overlap"
        if row["status"] != "not registered":
            for path in sorted(overlap.glob(f"overlap_{source}_to_*.png")):
                images.append(_image_html(path, OVERLAY_SIZE, f"Overlay of {title}"))
            for path in sorted(overlap.glob(f"zoom/zoom_{source}_to_*.png")):
                images.append(_image_html(path, ZOOM_SIZE, f"Zoomed-in crop of {title}"))
    reasons = "".join(f"<li>{escape(reason)}</li>" for reason in row["reasons"])
    return (
        f'<section><h2>{escape(title)} <span class="status {row["status"].replace(" ", "-")}">{row["status"]}</span>'
        f'</h2><div class="path">{escape(str(row["project"].resolve()))}</div>'
        + (f"<ul>{reasons}</ul>" if reasons else "")
        + (_measures_html(row["quality"]) if row["quality"] else "")
        + f'<div class="images">{"".join(images)}</div></section>\n'
    )


def write_quality_report(paths: ty.Iterable[PathLike], output: PathLike) -> list[ReportRow]:
    """Write the quality of every registration of the projects to one HTML page and to a CSV file next to it.

    The page includes the overlays and zoomed-in crops that were made when the projects were registered, at a reduced
    size, so it can be shared as a single file.

    Parameters
    ----------
    paths : iterable of PathLike
        Project directories.
    output : PathLike
        Path of the HTML page. The CSV file has the same name, with the extension `.csv`. Both are replaced.

    Returns
    -------
    list of ReportRow
        One row per registration, worst first.
    """
    rows = collect_quality(paths)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output.with_suffix(".csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["project", "source", "target", "status", "reasons", *MEASURES])
        for row in rows:
            quality = row["quality"] or {}
            writer.writerow(
                [
                    str(row["project"].resolve()),
                    row["source"],
                    row["target"],
                    row["status"],
                    "; ".join(row["reasons"]),
                    *(quality.get(key) for key in MEASURES),
                ]
            )

    counts = Counter(row["status"] for row in rows)
    summary = "".join(
        f'<tr><td class="status {status.replace(" ", "-")}">{status}</td><td class="number">{counts[status]}</td></tr>'
        for status in STATUSES
        if counts[status]
    )
    with open(output, "w", encoding="utf-8") as file:
        file.write(
            '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>Registration quality</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<style>{_STYLE}</style></head><body><h1>Registration quality</h1>"
            f"<table><tr><th>Status</th><th>Registrations</th></tr>{summary}</table>\n"
        )
        # one at a time, as the images of many projects take a lot of memory
        for row in rows:
            file.write(_row_html(row))
        file.write("</body></html>\n")
    return rows
