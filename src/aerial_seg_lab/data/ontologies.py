"""Built-in native ontologies.

Raw IDs are the values stored in the released masks. Training IDs are contiguous
and zero-based. Do not reuse raw IDs to interpret model predictions.
"""

from types import MappingProxyType
from typing import Mapping

from aerial_seg_lab.data.ontology import ClassDefinition, LabelOntology


FLAIR_12 = LabelOntology(
    name="flair-12",
    source="https://ignf.github.io/FLAIR/",
    classes=(
        ClassDefinition(1, 0, "building", (219, 14, 154)),
        ClassDefinition(2, 1, "pervious surface", (147, 142, 123)),
        ClassDefinition(3, 2, "impervious surface", (248, 12, 0)),
        ClassDefinition(4, 3, "bare soil", (169, 113, 1)),
        ClassDefinition(5, 4, "water", (21, 83, 174)),
        ClassDefinition(6, 5, "coniferous", (25, 74, 38)),
        ClassDefinition(7, 6, "deciduous", (70, 228, 131)),
        ClassDefinition(8, 7, "brushwood", (243, 166, 13)),
        ClassDefinition(9, 8, "vineyard", (102, 0, 130)),
        ClassDefinition(10, 9, "herbaceous vegetation", (85, 255, 0)),
        ClassDefinition(11, 10, "agricultural land", (255, 243, 13)),
        ClassDefinition(12, 11, "plowed land", (228, 223, 124)),
    ),
)


SKYSCAPES_DENSE_20 = LabelOntology(
    name="skyscapes-dense-20",
    source=(
        "https://www.dlr.de/en/eoc/about-us/remote-sensing-technology-institute/"
        "photogrammetry-and-image-analysis/public-datasets/dlr-skyscapes"
    ),
    classes=(
        ClassDefinition(1, 0, "low vegetation", (244, 35, 232)),
        ClassDefinition(2, 1, "paved road", (102, 102, 156)),
        ClassDefinition(3, 2, "non paved road", (190, 153, 153)),
        ClassDefinition(4, 3, "paved parking place", (153, 153, 153)),
        ClassDefinition(5, 4, "non paved parking place", (250, 170, 30)),
        ClassDefinition(6, 5, "bikeways", (152, 251, 152)),
        ClassDefinition(7, 6, "sidewalks", (70, 130, 180)),
        ClassDefinition(8, 7, "entrance exit", (107, 142, 35)),
        ClassDefinition(9, 8, "danger area", (220, 220, 0)),
        ClassDefinition(10, 9, "lane-markings", (255, 0, 0)),
        ClassDefinition(11, 10, "building", (220, 20, 60)),
        ClassDefinition(12, 11, "car", (125, 0, 142)),
        ClassDefinition(13, 12, "trailer", (170, 200, 40)),
        ClassDefinition(14, 13, "van", (200, 60, 100)),
        ClassDefinition(15, 14, "truck", (150, 18, 80)),
        ClassDefinition(16, 15, "long truck", (81, 180, 81)),
        ClassDefinition(17, 16, "bus", (190, 241, 21)),
        ClassDefinition(18, 17, "clutter", (11, 119, 32)),
        ClassDefinition(19, 18, "impervious surface", (120, 240, 120)),
        ClassDefinition(20, 19, "tree", (70, 70, 70)),
    ),
)


SHARED_AERIAL_3 = LabelOntology(
    name="shared-aerial-3",
    source="docs/SHARED_ONTOLOGY_PROTOCOL.md",
    classes=(
        ClassDefinition(0, 0, "building", (220, 20, 60)),
        ClassDefinition(1, 1, "artificial surface", (120, 120, 120)),
        ClassDefinition(2, 2, "vegetation", (70, 180, 90)),
    ),
)


BUILTIN_ONTOLOGIES: Mapping[str, LabelOntology] = MappingProxyType(
    {
        FLAIR_12.name: FLAIR_12,
        SKYSCAPES_DENSE_20.name: SKYSCAPES_DENSE_20,
        SHARED_AERIAL_3.name: SHARED_AERIAL_3,
    }
)


def get_ontology(name: str) -> LabelOntology:
    """Return a built-in ontology by its stable, case-insensitive name."""

    key = name.strip().casefold()
    try:
        return BUILTIN_ONTOLOGIES[key]
    except KeyError as error:
        available = ", ".join(sorted(BUILTIN_ONTOLOGIES))
        raise KeyError(f"Unknown ontology {name!r}. Available ontologies: {available}") from error

