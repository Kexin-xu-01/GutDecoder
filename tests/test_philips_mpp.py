"""Philips TIFFs store the pixel size in their XML only (e.g. 32150_24_1H.tiff of the adjacent Hirschsprung slides)."""
import numpy as np
import pytest

from gutdecoder.stain_norm._readers import _mpp_from_philips

SPACING = '<Attribute Name="DICOM_PIXEL_SPACING" Group="0x0028" Element="0x0030" PMSVR="IDoubleArray">&quot;{0}&quot; &quot;{0}&quot;</Attribute>'


def _image(kind, *spacings):
    levels = "".join(f'<DataObject ObjectType="PixelDataRepresentation">{SPACING.format(s)}</DataObject>' for s in spacings)
    return (f'<DataObject ObjectType="DPScannedImage"><Attribute Name="PIM_DP_IMAGE_TYPE">{kind}</Attribute>'
            f'<Attribute Name="LEVELS"><Array>{levels}</Array></Attribute></DataObject>')


def _xml(*images):
    return ('<?xml version="1.0" encoding="UTF-8" ?>\n<DataObject ObjectType="DPUfsImport"><Attribute Name="PIM_DP_SCANNED_IMAGES">'
            f'<Array>{"".join(images)}</Array></Attribute></DataObject>')


def test_finest_level_of_the_slide_image_is_used():
    assert _mpp_from_philips(_xml(_image("MACROIMAGE", 0.0001), _image("WSI", 0.0005, 0.00025, 0.001))) == pytest.approx(0.25)


@pytest.mark.parametrize("text", [None, "", "ImageJ=1.53", '<DataObject ObjectType="DPUfsImport">', _xml(_image("WSI"))])
def test_other_or_broken_descriptions_give_none(text):
    assert _mpp_from_philips(text) is None


@pytest.mark.parametrize("description, expected", [(_xml(_image("WSI", 0.00025, 0.0005)), 0.25), (None, 0.5)])
def test_slide_source_reads_it(tmp_path, description, expected):
    tifffile = pytest.importorskip("tifffile")
    from gutdecoder.stain_norm._readers_tiled import SlideSource
    path = tmp_path / "slide.tiff"
    options = {} if description else {"resolution": (20000, 20000), "resolutionunit": "CENTIMETER"}
    tifffile.imwrite(path, np.full((512, 512, 3), 200, np.uint8), tile=(256, 256), photometric="rgb", description=description, metadata=None, **options)
    with SlideSource(path) as source:
        assert source.native_mpp == pytest.approx(expected)
