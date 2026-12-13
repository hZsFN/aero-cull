"""Safe, non-destructive, atomic Adobe/FastRawViewer XMP sidecar reader and writer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple
import os
import re
import tempfile
import xml.etree.ElementTree as ET

NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_XMP = "http://ns.adobe.com/xap/1.0/"
NS_XMPMM = "http://ns.adobe.com/xap/1.0/mm/"
NS_PHOTOSHOP = "http://ns.adobe.com/photoshop/1.0/"
NS_LIBRAW = "http://ns.libraw.com/librawxmp/1.0/"
NS_CRS = "http://ns.adobe.com/camera-raw-settings/1.0/"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_EXIF = "http://ns.adobe.com/exif/1.0/"
NS_TIFF = "http://ns.adobe.com/tiff/1.0/"
NS_AUX = "http://ns.adobe.com/exif/1.0/aux/"

STANDARD_NAMESPACES: Dict[str, str] = {
    "x": NS_X,
    "rdf": NS_RDF,
    "xmp": NS_XMP,
    "xmpMM": NS_XMPMM,
    "photoshop": NS_PHOTOSHOP,
    "libraw": NS_LIBRAW,
    "crs": NS_CRS,
    "dc": NS_DC,
    "exif": NS_EXIF,
    "tiff": NS_TIFF,
    "aux": NS_AUX,
}

_XMLNS_RE = re.compile(r'xmlns:([A-Za-z_][\w.-]*)="([^"]+)"')
_TAG_RATING = f"{{{NS_XMP}}}Rating"
_TAG_LABEL = f"{{{NS_XMP}}}Label"
_TAG_METADATA_DATE = f"{{{NS_XMP}}}MetadataDate"
_TAG_SIDECAR_EXT = f"{{{NS_PHOTOSHOP}}}SidecarForExtension"
_TAG_RDF_RDF = f"{{{NS_RDF}}}RDF"
_TAG_RDF_DESC = f"{{{NS_RDF}}}Description"
_ATTR_RDF_ABOUT = f"{{{NS_RDF}}}about"
_ATTR_X_XMPTK = f"{{{NS_X}}}xmptk"


@dataclass
class ExistingXMPState:
    exists: bool = False
    rating: Optional[int] = None
    label: Optional[str] = None
    xmptk: Optional[str] = None
    is_aerocull_only: bool = False

    @property
    def has_manual_rating_or_label(self) -> bool:
        return (self.rating is not None and self.rating != 0) or bool(self.label)


_EXTERNAL_EDIT_NS_PREFIXES = (
    f"{{{NS_CRS}}}",
    f"{{{NS_LIBRAW}}}",
    f"{{{NS_XMPMM}}}",
)


def _has_external_edit_tags(desc: ET.Element) -> bool:
    for attr_key in desc.attrib:
        if attr_key.startswith(_EXTERNAL_EDIT_NS_PREFIXES):
            return True
    for child in desc:
        if child.tag.startswith(_EXTERNAL_EDIT_NS_PREFIXES):
            return True
    return False


def _register_namespaces(xml_text: Optional[str] = None) -> None:
    for prefix, uri in STANDARD_NAMESPACES.items():
        ET.register_namespace(prefix, uri)
    if xml_text:
        for prefix, uri in _XMLNS_RE.findall(xml_text):
            try:
                ET.register_namespace(prefix, uri)
            except ValueError:
                pass


def _find_description(root: ET.Element) -> Optional[ET.Element]:
    rdf = root.find(_TAG_RDF_RDF)
    if rdf is None:
        if root.tag == _TAG_RDF_RDF:
            rdf = root
        else:
            return None
    return rdf.find(_TAG_RDF_DESC)


def read_xmp_state(xmp_path: Path) -> ExistingXMPState:
    """Read existing xmp:Rating and xmp:Label from an XMP sidecar file if present."""
    if not xmp_path.exists():
        return ExistingXMPState(exists=False)
    try:
        text = xmp_path.read_text(encoding="utf-8", errors="replace")
        root = ET.fromstring(text)
    except Exception:
        return ExistingXMPState(exists=True)

    xmptk = root.attrib.get(_ATTR_X_XMPTK)
    desc = _find_description(root)
    if desc is None:
        return ExistingXMPState(exists=True, xmptk=xmptk, is_aerocull_only=False)

    rating: Optional[int] = None
    rating_raw = desc.attrib.get(_TAG_RATING)
    if rating_raw is None:
        rating_el = desc.find(_TAG_RATING)
        if rating_el is not None and rating_el.text is not None:
            rating_raw = rating_el.text.strip()
    if rating_raw is not None:
        try:
            rating = int(float(rating_raw))
        except ValueError:
            rating = None

    label: Optional[str] = None
    label_raw = desc.attrib.get(_TAG_LABEL)
    if label_raw is None:
        label_el = desc.find(_TAG_LABEL)
        if label_el is not None and label_el.text is not None:
            label_raw = label_el.text.strip()
    if label_raw:
        label = label_raw

    is_aerocull_only = bool(
        xmptk
        and xmptk.lower().startswith("aerocull")
        and not _has_external_edit_tags(desc)
    )

    return ExistingXMPState(
        exists=True,
        rating=rating,
        label=label,
        xmptk=xmptk,
        is_aerocull_only=is_aerocull_only,
    )


def _local_iso_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _create_fresh_xmp_tree(raw_ext: str) -> Tuple[ET.Element, ET.Element]:
    root = ET.Element(f"{{{NS_X}}}xmpmeta", {_ATTR_X_XMPTK: "AeroCull XMP 1.0"})
    rdf = ET.SubElement(root, _TAG_RDF_RDF)
    desc = ET.SubElement(rdf, _TAG_RDF_DESC, {_ATTR_RDF_ABOUT: ""})
    ext_el = ET.SubElement(desc, _TAG_SIDECAR_EXT)
    ext_el.text = raw_ext.lstrip(".").upper() or "ARW"
    return root, desc


def _upsert_child_text(desc: ET.Element, tag: str, value: Optional[str]) -> None:
    """Store value as child element (matching FastRawViewer format) and clear duplicate attribute."""
    if tag in desc.attrib:
        del desc.attrib[tag]

    existing = desc.findall(tag)
    if value is None or value == "":
        for el in existing:
            desc.remove(el)
        return

    if existing:
        existing[0].text = value
        for dup in existing[1:]:
            desc.remove(dup)
    else:
        el = ET.SubElement(desc, tag)
        el.text = value


def _indent_tree(elem: ET.Element, level: int = 0) -> None:
    """Pretty-indent XML matching FastRawViewer's readable 3-space style."""
    indent = "\n" + "   " * level
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "   "
        for child in elem:
            _indent_tree(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = indent + "   "
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = indent
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = indent


def write_xmp_rating_label(
    xmp_path: Path,
    rating: int,
    label: Optional[str],
    raw_ext: str = "ARW",
    overwrite_existing: Optional[bool] = None,
    write_mode: str = "skip",
    dry_run: bool = False,
) -> str:
    """Atomically write or merge xmp:Rating and xmp:Label into a FastRawViewer-compatible XMP file.

    write_mode:
      - 'skip'         : never touch any existing .xmp file (default)
      - 'upgrade_only' : for manual/FRV-edited .xmp, overwrite ONLY when new rating > existing rating
                         (never downgrade!); for untouched AeroCull-only .xmp, refresh freely with new scoring
      - 'overwrite'    : overwrite xmp:Rating and xmp:Label while preserving all other fields (crs:*, libraw:*)

    Returns one of: 'created', 'updated', 'skipped', 'dry_run'.
    """
    # Legacy bool compatibility
    mode = write_mode
    if overwrite_existing is not None:
        mode = "overwrite" if overwrite_existing else "skip"

    existing_text: Optional[str] = None
    is_update = xmp_path.exists()
    clamped_rating = max(-1, min(5, int(rating)))

    if is_update:
        if mode == "skip":
            return "skipped"
        if mode == "upgrade_only":
            state = read_xmp_state(xmp_path)
            if state.is_aerocull_only:
                # Untouched AeroCull sidecar: refresh if rating or label changed; skip no-op rewrites
                if state.rating == clamped_rating and (state.label or "") == (label or ""):
                    return "skipped"
            else:
                # Edited by FastRawViewer / Lightroom / user: strictly upgrade-only, never downgrade!
                old_rating = state.rating if state.rating is not None else 0
                if clamped_rating <= old_rating:
                    return "skipped"

    if dry_run:
        return "dry_run"

    root: Optional[ET.Element] = None
    desc: Optional[ET.Element] = None

    if is_update:
        try:
            existing_text = xmp_path.read_text(encoding="utf-8", errors="replace")
            _register_namespaces(existing_text)
            root = ET.fromstring(existing_text)
            desc = _find_description(root)
        except Exception:
            root = None
            desc = None

    if root is None or desc is None:
        _register_namespaces(None)
        root, desc = _create_fresh_xmp_tree(raw_ext)

    _upsert_child_text(desc, _TAG_RATING, str(clamped_rating))
    _upsert_child_text(desc, _TAG_LABEL, label)
    _upsert_child_text(desc, _TAG_METADATA_DATE, _local_iso_timestamp())

    if desc.find(_TAG_SIDECAR_EXT) is None and _TAG_SIDECAR_EXT not in desc.attrib:
        _upsert_child_text(desc, _TAG_SIDECAR_EXT, raw_ext.lstrip(".").upper() or "ARW")

    _indent_tree(root)
    xml_out = ET.tostring(root, encoding="unicode", xml_declaration=False) + "\n"

    # Atomic replace in same directory to avoid partial writes on interruption
    xmp_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".aerocull_", suffix=".tmp", dir=str(xmp_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(xml_out)
        os.replace(tmp_name, xmp_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    return "updated" if is_update else "created"
