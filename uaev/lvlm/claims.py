"""Turn a VLM caption into object claims that can be checked against the camera frame."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# canonical object -> words that name it (singular; plurals handled below)
LEXICON: Dict[str, Tuple[str, ...]] = {
    "person": ("person", "people", "man", "men", "woman", "women", "pedestrian", "pedestrians", "boy", "girl",
               "child", "children", "kid", "kids", "walker", "rider", "cyclist", "crowd", "someone", "guy"),
    "bicycle": ("bicycle", "bike", "cycle"),
    "car": ("car", "sedan", "suv", "van", "taxi", "hatchback", "jeep"),
    "motorcycle": ("motorcycle", "motorbike", "scooter", "moped"),
    "bus": ("bus", "buses", "coach", "minibus"),
    "truck": ("truck", "lorry", "pickup", "trailer"),
    "vehicle": ("vehicle", "automobile"),  # not "traffic": "traffic camera" is not a vehicle claim
    # objects that never appear on these road scenes: any mention is a hallucination
    "boat": ("boat", "ship", "yacht"),
    "train": ("train", "tram", "locomotive"),
    "airplane": ("airplane", "aeroplane", "plane", "aircraft", "jet"),
    "horse": ("horse",),
    "dog": ("dog", "puppy"),
    "cat": ("cat",),
    "cow": ("cow", "cattle"),
}
ROAD = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
IMPOSSIBLE = ("boat", "train", "airplane", "horse")
VEHICLE_GROUP = ("car", "truck", "bus", "motorcycle")
COCO_ID = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "airplane": 4, "bus": 5, "train": 6, "truck": 7,
           "boat": 8, "cat": 15, "dog": 16, "horse": 17, "cow": 19}
NEGATIONS = ("no", "not", "without", "none", "nobody", "neither", "nor", "absent", "empty of")

_WORD2OBJ: Dict[str, str] = {}
for _obj, _words in LEXICON.items():
    for _w in _words:
        _WORD2OBJ[_w] = _obj


@dataclass
class Claim:
    obj: str            # canonical object, e.g. "car" (or "vehicle" for the generic word)
    word: str           # word as written in the caption
    span: Tuple[int, int]
    negated: bool = False


def _canon(token: str) -> Optional[str]:
    t = token.lower()
    if t in _WORD2OBJ:
        return _WORD2OBJ[t]
    for suf in ("es", "s"):
        if t.endswith(suf) and t[: -len(suf)] in _WORD2OBJ:
            return _WORD2OBJ[t[: -len(suf)]]
    return None


def extract_claims(text: str) -> List[Claim]:
    """Object mentions in order. A mention is negated when a negation word appears in the
    three words before it within the same clause ("no cars", "without any people")."""
    claims: List[Claim] = []
    for m in re.finditer(r"[A-Za-z]+(?:\s+(?:light|sign))?", text):
        word = m.group(0)
        obj = _canon(word.split()[0])
        if obj is None:
            continue
        # "traffic light", "traffic sign": not a vehicle claim
        if word.lower().startswith("traffic") and " " in word:
            continue
        before = re.split(r"[,.;:!?]", text[: m.start()])[-1].lower().split()[-3:]
        negated = any(w in NEGATIONS for w in before)
        claims.append(Claim(obj=obj, word=word.split()[0], span=(m.start(), m.start() + len(word.split()[0])),
                            negated=negated))
    return claims


def asserted_objects(text: str) -> List[str]:
    """Unique canonical objects the caption says ARE present."""
    seen: List[str] = []
    for c in extract_claims(text):
        if not c.negated and c.obj not in seen:
            seen.append(c.obj)
    return seen
