"""Unit tests for FastRawViewer-compatible XMP sidecar reading and atomic merging."""

from pathlib import Path
import xml.etree.ElementTree as ET

from aero_cull.xmp_writer import read_xmp_state, write_xmp_rating_label

SAMPLE_FRV_XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 5.6.0">
   <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
      <rdf:Description rdf:about=""
            xmlns:xmp="http://ns.adobe.com/xap/1.0/"
            xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
            xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
            xmlns:libraw="http://ns.libraw.com/librawxmp/1.0/"
            xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">
         <xmp:Rating>1</xmp:Rating>
         <xmp:MetadataDate>2026-12-12T20:34:16+08:00</xmp:MetadataDate>
         <photoshop:SidecarForExtension>ARW</photoshop:SidecarForExtension>
         <libraw:Exposure>0.700000</libraw:Exposure>
         <crs:Temperature>5519</crs:Temperature>
         <crs:Tint>0</crs:Tint>
      </rdf:Description>
   </rdf:RDF>
</x:xmpmeta>
"""


def test_create_fresh_xmp(tmp_path: Path):
    xmp_path = tmp_path / "DSC00001.xmp"
    status = write_xmp_rating_label(xmp_path, rating=5, label="Green", raw_ext="ARW")
    assert status == "created"
    assert xmp_path.exists()

    state = read_xmp_state(xmp_path)
    assert state.exists is True
    assert state.rating == 5
    assert state.label == "Green"

    text = xmp_path.read_text(encoding="utf-8")
    assert "<xmp:Rating>5</xmp:Rating>" in text
    assert "<xmp:Label>Green</xmp:Label>" in text
    assert "<photoshop:SidecarForExtension>ARW</photoshop:SidecarForExtension>" in text


def test_merge_preserves_frv_and_crs_metadata(tmp_path: Path):
    xmp_path = tmp_path / "DSC02289.xmp"
    xmp_path.write_text(SAMPLE_FRV_XMP, encoding="utf-8")

    status = write_xmp_rating_label(
        xmp_path, rating=5, label="Green", overwrite_existing=True
    )
    assert status == "updated"

    state = read_xmp_state(xmp_path)
    assert state.rating == 5
    assert state.label == "Green"

    text = xmp_path.read_text(encoding="utf-8")
    assert "ns0:" not in text
    assert "<crs:Temperature>5519</crs:Temperature>" in text
    assert "<libraw:Exposure>0.700000</libraw:Exposure>" in text


def test_skip_existing_manual_rating(tmp_path: Path):
    xmp_path = tmp_path / "DSC02334.xmp"
    xmp_path.write_text(SAMPLE_FRV_XMP, encoding="utf-8")

    status = write_xmp_rating_label(
        xmp_path, rating=3, label="Green", overwrite_existing=False
    )
    assert status == "skipped"
    state = read_xmp_state(xmp_path)
    assert state.rating == 1
    assert state.label is None


def test_skip_existing_zero_rating_xmp_by_default(tmp_path: Path):
    xmp_path = tmp_path / "DSC02289.xmp"
    xmp_path.write_text(SAMPLE_FRV_XMP.replace("<xmp:Rating>1</xmp:Rating>", "<xmp:Rating>0</xmp:Rating>"), encoding="utf-8")
    status = write_xmp_rating_label(
        xmp_path, rating=3, label="Green", write_mode="skip"
    )
    assert status == "skipped"
    assert read_xmp_state(xmp_path).rating == 0


def test_upgrade_only_mode_upgrades_higher_star_never_downgrades(tmp_path: Path):
    xmp_path = tmp_path / "DSC00358.xmp"
    # Existing manual 2★ photo
    xmp_path.write_text(
        SAMPLE_FRV_XMP.replace("<xmp:Rating>1</xmp:Rating>", "<xmp:Rating>2</xmp:Rating>"),
        encoding="utf-8",
    )

    # Attempting to write lower (1★) or equal (2★) MUST skip!
    assert write_xmp_rating_label(xmp_path, rating=1, label="Yellow", write_mode="upgrade_only") == "skipped"
    assert read_xmp_state(xmp_path).rating == 2
    assert write_xmp_rating_label(xmp_path, rating=2, label="Yellow", write_mode="upgrade_only") == "skipped"
    assert read_xmp_state(xmp_path).rating == 2

    # Writing strictly higher (3★) succeeds, preserves crs/libraw metadata, and stays non-AeroCull-only!
    assert write_xmp_rating_label(xmp_path, rating=3, label="Blue", write_mode="upgrade_only") == "updated"
    st = read_xmp_state(xmp_path)
    assert st.rating == 3
    assert st.label == "Blue"
    assert st.is_aerocull_only is False
    assert "<crs:Temperature>5519</crs:Temperature>" in xmp_path.read_text(encoding="utf-8")

    # Subsequent downgrade attempt on that upgraded FRV file STILL skips!
    assert write_xmp_rating_label(xmp_path, rating=1, label="Green", write_mode="upgrade_only") == "skipped"
    assert read_xmp_state(xmp_path).rating == 3


def test_upgrade_only_refreshes_aerocull_only_xmp_while_protecting_frv(tmp_path: Path):
    # 1. File originally created by AeroCull (never edited in FRV)
    ac_xmp = tmp_path / "DSC00002.xmp"
    assert write_xmp_rating_label(ac_xmp, rating=3, label="Green", raw_ext="ARW") == "created"
    st = read_xmp_state(ac_xmp)
    assert st.is_aerocull_only is True

    # Identical rewrite is skipped as a no-op
    assert write_xmp_rating_label(ac_xmp, rating=3, label="Green", write_mode="upgrade_only") == "skipped"

    # Changing preset lowers 3★ -> 1★: AeroCull-only sidecar IS refreshed so FRV matches GUI 1:1
    assert write_xmp_rating_label(ac_xmp, rating=1, label="Green", write_mode="upgrade_only") == "updated"
    st2 = read_xmp_state(ac_xmp)
    assert st2.rating == 1
    assert st2.is_aerocull_only is True

    # Under 'skip' mode, even AeroCull-only sidecars are still untouched
    assert write_xmp_rating_label(ac_xmp, rating=3, label="Blue", write_mode="skip") == "skipped"
    assert read_xmp_state(ac_xmp).rating == 1

    # 2. Simulate FastRawViewer editing the file (rewrites xmptk to XMP Core 5.6.0, no crs tags)
    frv_edited = tmp_path / "DSC00261.xmp"
    frv_edited.write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 5.6.0">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
        "<xmp:Rating>4</xmp:Rating><xmp:Label>Blue</xmp:Label>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>\n",
        encoding="utf-8",
    )
    st_frv = read_xmp_state(frv_edited)
    assert st_frv.is_aerocull_only is False
    assert write_xmp_rating_label(frv_edited, rating=0, label="Red", write_mode="upgrade_only") == "skipped"
    assert read_xmp_state(frv_edited).rating == 4
    assert read_xmp_state(frv_edited).label == "Blue"


def test_normalizes_attribute_rating_to_child_without_duplicates(tmp_path: Path):
    xmp_path = tmp_path / "attr_style.xmp"
    xmp_path.write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmp:Rating="2" xmp:Label="Red"/>'
        "</rdf:RDF></x:xmpmeta>",
        encoding="utf-8",
    )
    write_xmp_rating_label(xmp_path, rating=3, label="Yellow", overwrite_existing=True)
    root = ET.fromstring(xmp_path.read_text(encoding="utf-8"))
    desc = root.find(
        "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}RDF/"
        "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description"
    )
    assert "{http://ns.adobe.com/xap/1.0/}Rating" not in desc.attrib
    assert "{http://ns.adobe.com/xap/1.0/}Label" not in desc.attrib
    state = read_xmp_state(xmp_path)
    assert state.rating == 3
    assert state.label == "Yellow"
