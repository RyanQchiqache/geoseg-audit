"""Reviewed built-in mappings between native and shared ontologies."""

from types import MappingProxyType
from typing import Mapping

from aerial_seg_lab.data.ontologies import FLAIR_12, SHARED_AERIAL_3, SKYSCAPES_DENSE_20
from aerial_seg_lab.data.shared import SharedLabelMapping


FLAIR_12_TO_SHARED_AERIAL_3 = SharedLabelMapping(
    name="flair-12_to_shared-aerial-3_v1",
    source=FLAIR_12,
    target=SHARED_AERIAL_3,
    items=(
        (0, 0),  # building
        (2, 1),  # impervious surface -> artificial surface
        (5, 2),  # coniferous
        (6, 2),  # deciduous
        (7, 2),  # brushwood
        (8, 2),  # vineyard
        (9, 2),  # herbaceous vegetation
        (10, 2),  # agricultural land
    ),
    rationale=(
        "Conservative land-cover correspondence. Pervious surface, bare soil, water, and "
        "plowed land are excluded because SkyScapes-Dense has no direct equivalents."
    ),
)


SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3 = SharedLabelMapping(
    name="skyscapes-dense-20_to_shared-aerial-3_v1",
    source=SKYSCAPES_DENSE_20,
    target=SHARED_AERIAL_3,
    items=(
        (10, 0),  # building
        (1, 1),  # paved road
        (3, 1),  # paved parking place
        (5, 1),  # bikeways
        (6, 1),  # sidewalks
        (8, 1),  # danger area
        (9, 1),  # lane-markings
        (18, 1),  # impervious surface
        (0, 2),  # low vegetation
        (19, 2),  # tree
    ),
    rationale=(
        "Conservative three-class correspondence. Only clearly paved/artificial surfaces are "
        "merged; non-paved and semantically ambiguous classes are excluded."
    ),
)


BUILTIN_SHARED_MAPPINGS: Mapping[str, SharedLabelMapping] = MappingProxyType(
    {
        FLAIR_12_TO_SHARED_AERIAL_3.name: FLAIR_12_TO_SHARED_AERIAL_3,
        SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3.name: SKYSCAPES_DENSE_20_TO_SHARED_AERIAL_3,
    }
)

