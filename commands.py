"""Text -> command dict (two implementations) and command -> params."""
import datetime as _dt
import difflib
import json as _json
import os
import re
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

import anatomy
import hue
import lexicon
from transfer import (
    ANATOMICAL_CENTRES_HU, ANATOMICAL_WIDTHS_HU, CENTER_RANGE, N_PEAKS,
    PARAMS_PER_PEAK, SHOW_ONLY_MAX_WIDTH_HU, TISSUE_BANDS, TISSUE_HU,
    WIDTH_RANGE, _from_range, _from_unit, default_params, peak_internal,
)

# Vocabulary lives in data/lexicon.json (lexicon.py), shared with speech
# recognition and the LLM prompt.
_LEX = lexicon.get()
CLASS_SYNONYMS = {name: list(_LEX["classes"][name]) for name in anatomy.CANONICAL_CLASSES}
_CLASS_LOOKUP = sorted(
    ((phrase, cls) for cls, phrases in CLASS_SYNONYMS.items() for phrase in phrases),
    key=lambda t: -len(t[0]),
)

# fat/air/spongy are retired -- no goal class isolates them any more, and
# silently remapping them to something else would corrupt collected
# preference data. The rule parser rejects them outright.
RETIRED_CLASS_WORDS = {name: list(words) for name, words in _LEX["retired"].items()}
_RETIRED_LOOKUP = sorted(
    ((phrase, name) for name, phrases in RETIRED_CLASS_WORDS.items() for phrase in phrases),
    key=lambda t: -len(t[0]),
)


class RetiredClassError(ValueError):
    """A retired class (fat/air/spongy) was named: refused, never remapped."""


# "push the rest into the background" is an idiom, not the retired air class
# (2026-11-15 session: it refused a valid show-only).
_BACKGROUND_IDIOM = re.compile(r"\b(?:in|into|to) the background\b")


def _check_retired(t: str) -> None:
    t = _BACKGROUND_IDIOM.sub(" ", t)
    for phrase, name in _RETIRED_LOOKUP:
        if re.search(rf"\b{re.escape(phrase)}\b", t):
            raise RetiredClassError(
                f"{name!r} is no longer a supported class -- the supported "
                f"classes are: {', '.join(CLASS_SYNONYMS)}"
            )


def _find_class(text: str):
    for phrase, cls in _CLASS_LOOKUP:
        if phrase in text:
            return cls
    return None


def _split_class_list(text: str) -> list:
    """'bone and lungs' / 'bone, lungs' / 'bone + lungs' -> ['skeleton', 'lungs']."""
    parts = re.split(r"\s*(?:,|\+|\band\b)\s*", text.strip())
    classes = []
    for part in parts:
        cls = _find_class(part)
        if cls and cls not in classes:
            classes.append(cls)
    return classes


_STRENGTH_MODIFIER_WORDS = {"a bit": "slightly", "a lot": "strongly", "much": "strongly"}


def _parse_relative_clause(clause: str):
    """One relative clause -> a single relative command dict, or None if the
    clause isn't one of the recognized relative phrasings."""
    m = re.search(r"\b(increase|decrease)\s+(opacity|width|sharpness|brightness)\s+(?:for|of)\s+([\w ]+)", clause)
    if m:
        direction, attr_word, target_text = m.group(1), m.group(2), m.group(3)
        attribute = ATTRIBUTE_WORD_ALIASES.get(attr_word, attr_word)
        strength = _strength_in(target_text)
        cls = _find_class(target_text)
        if cls:
            return {"target": cls, "attribute": attribute,
                    "direction": direction, "strength": strength}
        return None

    m = re.search(r"\b(?:(a bit|a lot|much)\s+)?(more|less)\s+([\w ]+)", clause)
    if m:
        modifier, verb, target_text = m.group(1), m.group(2), m.group(3)
        cls = _find_class(target_text)
        if cls:
            strength = _STRENGTH_MODIFIER_WORDS.get(modifier) or _strength_in(clause)
            direction = "increase" if verb == "more" else "decrease"
            return {"target": cls, "attribute": "opacity",
                    "direction": direction, "strength": strength}
    return None

COMMAND_REFERENCE = [
    {
        "category": "Opacity (relative)",
        "examples": ["increase opacity for skeleton strongly", "decrease opacity for lungs slightly",
                     "more bone", "a bit less soft tissue", "more heart", "more liver",
                     "more kidneys", "more spleen", "more aorta", "hide the lungs",
                     "remove the skeleton"],
        "description": "Nudge a class's visibility up or down by a relative amount. "
                        "\"hide\"/\"remove\" are a decrease at strength \"strongly\".",
    },
    {
        "category": "Opacity (absolute)",
        "examples": ["high opacity vessels", "low opacity for skeleton"],
        "description": "Set a class's visibility to a fixed low/medium/high level.",
    },
    {
        "category": "Show only",
        "examples": ["show only skeleton", "show only skeleton and lungs", "show only heart",
                     "show only vessels", "show only liver", "show only kidneys",
                     "show only spleen", "show me the lungs"],
        "description": "Isolate one or more classes, crushing every other peak to zero. "
                       "Isolation uses approximate HU bands, not anatomical guarantees; "
                       "overlapping tissues can remain visible.",
    },
    {
        "category": "Compound",
        "examples": ["high opacity vessels, low opacity skeleton",
                     "more bone, a bit less soft tissue"],
        "description": "Set several classes' levels, or nudge several classes' opacity, in one command.",
    },
    {
        "category": "Width / sharpness",
        "examples": ["sharpen the skeleton peak", "soften soft tissue", "increase width for lungs"],
        "description": "Adjust how spread out (blended) or narrow (selective) a class's peak is.",
    },
    {
        "category": "Brightness",
        "examples": ["brighten skeleton", "darken lungs", "brighten heart", "brighten liver",
                     "brighten kidneys", "brighten spleen", "low brightness for vessels"],
        "description": "Adjust a class's color brightness.",
    },
    {
        "category": "Center position",
        "examples": ["shift skeleton's center up", "move lungs down", "shift skeleton's position down"],
        "description": "Nudge where in Hounsfield space a class's peak sits, clamped to that class's own band.",
    },
    {
        "category": "Camera",
        "examples": ["rotate left", "tilt down", "zoom in"],
        "description": "Adjust the viewing angle or zoom level. Doesn't change the transfer function.",
    },
    {
        "category": "Reset",
        "examples": ["reset"],
        "description": "Return the transfer function to its default state.",
    },
]

DEFAULT_LLM_MODEL = "qwen2.5:7b"
UTTERANCE_LOG_PATH = "out/utterances.jsonl"
STRENGTH_WORDS = {"slightly": 0.15, "moderately": 0.35, "strongly": 0.6}
NEAR_THRESHOLD_HU = 300.0

DIRECT_VERBS = {
    "sharpen": ("width", "decrease", "moderately"),
    "soften": ("width", "increase", "moderately"),
    "brighten": ("brightness", "increase", "moderately"),
    "darken": ("brightness", "decrease", "moderately"),
    # There is no "hide" direction (see _SYSTEM_PROMPT): hiding a class
    # completely is "decrease" with strength "strongly". The LLM parser
    # already knows this from the prompt; the rule parser had no vocabulary
    # for "hide"/"remove" at all, so it raised on a very natural phrasing
    # instead of falling back to it.
    "hide": ("opacity", "decrease", "strongly"),
    "remove": ("opacity", "decrease", "strongly"),
    "reduce": ("opacity", "decrease", "moderately"),
}

ATTRIBUTE_WORD_ALIASES = {"sharpness": "width"}


def _normalise_text(text: str) -> str:
    t = re.sub(r"\s+", " ", text.lower().strip())
    return re.sub(r"[.!?]+$", "", t).strip()


_SLIGHT_RE = lexicon.strength_pattern(_LEX, "slightly")
_STRONG_RE = lexicon.strength_pattern(_LEX, "strongly")


def _strength_in(text: str, default: str = "moderately") -> str:
    """The strength a phrase asks for: an explicit strength word, or a
    modifier ("a bit", "a lot", "extremely"), else `default`."""
    for word in STRENGTH_WORDS:
        if re.search(rf"\b{word}\b", text):
            return word
    if _SLIGHT_RE.search(text):
        return "slightly"
    if _STRONG_RE.search(text):
        return "strongly"
    return default


def _find_classes(text: str) -> list:
    """Every class named in `text`, in order of appearance: whole words
    (plurals allowed), longest phrase first, no overlaps ("pulmonary tissue"
    is lungs, not lungs + soft)."""
    taken, found = [], []
    for phrase, cls in _CLASS_LOOKUP:
        for m in re.finditer(rf"\b{re.escape(phrase)}(?:s|es)?\b", text):
            if any(m.start() < end and start < m.end() for start, end in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), cls))
    classes = []
    for _, cls in sorted(found):
        if cls not in classes:
            classes.append(cls)
    return classes


_SINGLE_WORD_SYNONYMS = {phrase: cls for phrase, cls in _CLASS_LOOKUP if " " not in phrase}


def _fuzzy_classes(text: str) -> list:
    """Classes behind misspelt or misheard words ("langs" -> lungs), for a
    clause that names none exactly."""
    classes = []
    for word in re.findall(r"[a-z]+", text):
        if len(word) < 4:
            continue
        close = difflib.get_close_matches(word, _SINGLE_WORD_SYNONYMS, n=1, cutoff=0.8)
        if close and _SINGLE_WORD_SYNONYMS[close[0]] not in classes:
            classes.append(_SINGLE_WORD_SYNONYMS[close[0]])
    return classes


_RESET_RE = re.compile(r"\b(reset|revert|restore|start over|start again|from scratch|defaults?|original settings)\b"
                       r"|\bput (?:\w+ ){1,3}back\b")
_PRONOUN_RE = re.compile(r"\b(it|them|they|those|these|that|this)\b")
_RELATIVE_CUE_RE = re.compile(r"\b(more|less|increase\w*|decrease\w*|brighte\w*|darke\w*|lighte\w*)\b")
_SHOW_ONLY_RE = re.compile(r"\b(only|isolate|nothing but|exclusively)\b|^just\b|\b(show|display)\b(?! (more|less)\b)")
_BRIGHTNESS_RE = re.compile(r"\b(bright\w*|light(?:en|er)\w*|dark\w*|dim\w*)\b")
_DECREASE_RE = re.compile(
    r"\b(less|decrease\w*|reduc\w*|lower\w*|fade\w*|hide|hiding|remove|get rid of|eliminate|weaken\w*|"
    r"transparent|translucent|see through|dominat\w*|drown\w*|obscur\w*|block\w*|cut back|"
    r"too (?:strong|much|visible|opaque|prominent|dense))\b"
    r"|\b(?:turn|tone|dial)\w*\b.*\bdown\b|\bpull\w*\b.*\bback\b")
_INCREASE_RE = re.compile(
    r"\b(more|increase\w*|add|boost\w*|raise|bring\w*|stand out|emphasi[sz]e\w*|highlight\w*|"
    r"strengthen\w*|pop|punch\w*|enhance\w*|better|can'?t see|cannot see|barely|faint|invisible|"
    r"washed out|missing|visible|opaque|stronger)\b|\b(?:turn|dial)\w*\b.*\bup\b")
_BRIGHTNESS_DOWN_RE = re.compile(r"\b(darken\w*|darker|dim\w*|too bright|decrease\w*|reduc\w*|less|lower\w*)\b")
_BRIGHTNESS_UP_RE = re.compile(r"\b(brighten\w*|brighter|lighten\w*|lighter|too dark|increase\w*|more|raise)\b")


def _free_direction(clause: str, attribute: str):
    if attribute == "brightness":
        if _BRIGHTNESS_DOWN_RE.search(clause):
            return "decrease"
        if _BRIGHTNESS_UP_RE.search(clause):
            return "increase"
        return "decrease" if re.search(r"\b(dark|dim)", clause) else "increase"
    # Decrease cues first: "more transparent" and "less visible" are decreases.
    if _DECREASE_RE.search(clause):
        return "decrease"
    if _INCREASE_RE.search(clause):
        return "increase"
    return None


_NEGATOR_RE = re.compile(r"\b(less|too|not|no longer)\b")


def _parse_free_clause(clause: str, previous_target=None):
    """A clause in everyday words: a class (named, misspelt, or "it"/"them"
    for the previous clause's class) plus a cue for what should happen to it --
    a level ("high spleen", "set the liver to low"), a brightness word, or an
    opacity verb or description ("add", "tone down", "barely visible",
    "dominating the view"). Returns a list of sub-commands, or None."""
    classes = _find_classes(clause) or _fuzzy_classes(clause)
    if not classes:
        if previous_target is None or not _PRONOUN_RE.search(clause):
            return None
        classes = [previous_target]
    attribute = "brightness" if _BRIGHTNESS_RE.search(clause) else "opacity"
    level = re.search(r"\b(low|medium|high)\b", clause)
    if level:
        return [{"target": c, "attribute": attribute, "direction": "set", "level": level.group(1)}
                for c in classes]
    match = lexicon.find_cue_match(clause, _LEX)
    if match and match[0].get("direction") in ("increase", "decrease"):
        cue, start, phrase = match
        direction = cue["direction"]
        # "less transparent", "too dim", "no longer solid" mean the opposite
        # of the cue -- unless the phrase carries its own comparative
        # ("less opaque", "more transparent").
        if _NEGATOR_RE.search(clause[:start]) and not re.search(r"\b(less|more)\b", phrase):
            direction = "increase" if direction == "decrease" else "decrease"
        attribute = cue.get("attribute", attribute)
        strength = _strength_in(clause, cue.get("strength", "moderately"))
        return [{"target": c, "attribute": attribute, "direction": direction, "strength": strength}
                for c in classes]
    direction = _free_direction(clause, attribute)
    if direction is None:
        return None
    default = "strongly" if re.search(r"\b(hide|remove|get rid of|eliminate)\b", clause) else "moderately"
    strength = _strength_in(clause, default)
    return [{"target": c, "attribute": attribute, "direction": direction, "strength": strength}
            for c in classes]


def _cue_direction(t: str):
    cue = lexicon.find_cue(t, _LEX)
    return cue.get("direction") if cue else None


# "also show the liver", "show the liver too / as well": adds to what is
# shown rather than replacing it. "too" counts only at the end of a clause
# ("too strong" is a decrease cue).
_ALSO_RE = re.compile(r"\b(also|as well)\b|\btoo\b(?=(?: please)?$)")
_ALSO_SHOW_RE = re.compile(r"\b(show|display)\b")


def _parse_also_show(clause: str):
    """A show/display clause with "also"/"too"/"as well" -> an opacity
    increase of each class named, or None."""
    if not (_ALSO_RE.search(clause) and _ALSO_SHOW_RE.search(clause)):
        return None
    classes = _find_classes(clause) or _fuzzy_classes(clause)
    return [{"target": c, "attribute": "opacity", "direction": "increase", "strength": _strength_in(clause)}
            for c in classes] or None


def _parse_show_only(t: str):
    """"show only the heart", "just the kidneys", "isolate the liver", "I only
    want to see the vessels" -> show_only over every class named."""
    if not (_SHOW_ONLY_RE.search(t) or _cue_direction(t) == "show_only") or _RELATIVE_CUE_RE.search(t):
        return None
    if _ALSO_RE.search(t) and _ALSO_SHOW_RE.search(t):
        return None
    classes = _find_classes(t) or _fuzzy_classes(t)
    if not classes:
        return None
    return {"target": classes[0] if len(classes) == 1 else classes,
            "attribute": "opacity", "direction": "show_only", "strength": None}


def _parse_camera(t: str):
    m = re.search(r"\b(?:rotate|turn)\b(?:\s+\w+){0,3}?\s+(left|right)\b", t)
    if m:
        return {"camera": {"action": "rotate", "direction": m.group(1), "strength": _strength_in(t)}}
    m = re.search(r"\btilt\b(?:\s+\w+){0,2}?\s+(up|down)\b", t)
    if m:
        return {"camera": {"action": "tilt", "direction": m.group(1), "strength": _strength_in(t)}}
    m = re.search(r"\bzoom\s+(in|out)\b", t)
    if m:
        return {"camera": {"action": "zoom", "direction": m.group(1), "strength": _strength_in(t)}}
    return None


def _parse_grammar_clause(t: str):
    """The fixed grammar (`COMMAND_REFERENCE`) for one clause; a list of
    sub-commands, or None."""
    m = re.search(r"show\s+(more|less)\s+([\w ]+)", t)
    if m:
        cls = _find_class(m.group(2))
        if cls:
            return [{"target": cls, "attribute": "opacity",
                     "direction": "increase" if m.group(1) == "more" else "decrease",
                     "strength": "moderately"}]

    m = re.search(r"\b(sharpen|soften|brighten|darken|hide|remove|reduce)\b\s+([\w ]+)", t)
    if m:
        verb, target_text = m.group(1), m.group(2)
        attribute, direction, strength = DIRECT_VERBS[verb]
        cls = _find_class(target_text)
        if cls:
            return [{"target": cls, "attribute": attribute, "direction": direction,
                     "strength": _strength_in(target_text, strength)}]

    m = re.search(r"\b(?:shift|move)\s+([\w ]+?)(?:'s)?\s+(?:center|position)?\s*(up|down|higher|lower)\b", t)
    if m:
        cls = _find_class(m.group(1))
        if cls:
            direction = "increase" if m.group(2) in ("up", "higher") else "decrease"
            return [{"target": cls, "attribute": "center", "direction": direction, "strength": "moderately"}]

    # "high opacity vessels", "low opacity for skeleton", "high sharpness bone":
    # an absolute level per class+attribute, not a relative delta.
    subcommands = []
    for lm in re.finditer(r"(low|medium|high)\s+(opacity|width|sharpness|brightness)\s+(?:for\s+)?(?:the\s+)?(\w+)", t):
        cls = _find_class(lm.group(3))
        if cls:
            subcommands.append({"target": cls, "attribute": ATTRIBUTE_WORD_ALIASES.get(lm.group(2), lm.group(2)),
                                "direction": "set", "level": lm.group(1)})
    if subcommands:
        return subcommands

    single = _parse_relative_clause(t)
    return [single] if single else None


_PURPOSE_RE = re.compile(r"\s*\b(so that|so|in order to|because)\b.*$")
# "make the front more translucent so I can see the bones": the purpose
# names what to show, the main clause only how (and names no class).
_SEE_PURPOSE_RE = re.compile(
    r"\s*\b(?:so that|so|in order to)\s+(?:(?:i|we|you)\s+)?(?:can|could|will|would|may)?\s*"
    r"(?:see|view|look at|make out)\b(?P<what>.*)$")


def _parse_see_purpose(t: str):
    """Opacity increase of the classes a "so I can see X" clause names, when
    the clause before it names none ("make the front more translucent so I
    can see the bones" -> more skeleton). Strength from the main clause's
    modifier words. None otherwise -- "less soft tissue so I can see the
    bones" stays a soft tissue decrease."""
    m = _SEE_PURPOSE_RE.search(t)
    if not m or _find_classes(t[:m.start()]) or not t[:m.start()].strip():
        return None
    classes = _find_classes(m.group("what"))
    if not classes:
        return None
    main = t[:m.start()]
    strength = ("strongly" if _STRONG_RE.search(main) else "slightly" if _SLIGHT_RE.search(main)
                else "moderately")
    subs = [{"target": c, "attribute": "opacity", "direction": "increase", "strength": strength}
            for c in classes]
    return subs[0] if len(subs) == 1 else {"compound": subs}
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:[,;+]|\band\b|\bbut\b|\bthen\b|\bplus\b|\bwhile\b|\binstead\b(?!\s+of\b))\s*")


_FILLER_RE = re.compile(r"\b(please|again|even|the|a|an|just|okay|ok)\b")


def _is_modifier_only(clause: str) -> bool:
    """A clause with nothing but strength, verb or filler words ("extremely",
    "darken", "a lot please") belongs to its neighbour."""
    rest = clause
    for pattern in (_SLIGHT_RE, _STRONG_RE, _DECREASE_RE, _INCREASE_RE, _BRIGHTNESS_RE, _FILLER_RE):
        rest = pattern.sub(" ", rest)
    return not rest.strip() and not _find_classes(clause)


def _merge_modifier_clauses(clauses: list) -> list:
    if len(clauses) < 2:
        return clauses
    merged, pending = [], []
    for clause in clauses:
        if _is_modifier_only(clause):
            pending.append(clause)
            continue
        merged.append(" ".join(pending + [clause]))
        pending = []
    if pending:
        if not merged:
            return [" ".join(pending)]
        merged[-1] = " ".join([merged[-1]] + pending)
    return merged


def _is_reset(t: str) -> bool:
    return bool(_RESET_RE.search(t)) or _cue_direction(t) == "reset"


def _class_reset(classes: list) -> dict:
    return {"target": classes[0] if len(classes) == 1 else classes,
            "attribute": None, "direction": "reset", "strength": None}


def _is_class_list(clause: str) -> bool:
    """Nothing but class names and filler ("the liver", "lungs")."""
    if not _find_classes(clause):
        return False
    rest = clause
    for phrase, _ in _CLASS_LOOKUP:
        rest = re.sub(rf"\b{re.escape(phrase)}(?:s|es)?\b", " ", rest)
    return not _FILLER_RE.sub(" ", rest).strip()


def _split_clauses(t: str) -> list:
    return _merge_modifier_clauses([c for c in _CLAUSE_SPLIT_RE.split(t) if c])


# "everything except the heart", "all but the lungs", "the rest apart from ...":
# a change to every class but the named ones.
_EXCEPT_RE = re.compile(r"\b(?:everything|everyone|all|the rest|anything|every class)\b.*?"
                        r"\b(?:except(?: for)?|apart from|other than|besides|but)\b")


# "the picture is too dark overall", "make everything a bit darker".
_GLOBAL_RE = re.compile(r"\b(?:everything|overall|all over|the whole (?:image|picture|view|scene|thing|volume|body)"
                        r"|the (?:image|picture|view|scene|render\w*|volume))\b")


def _every_class(attribute: str, direction: str, strength: str) -> dict:
    return {"compound": [{"target": c, "attribute": attribute, "direction": direction, "strength": strength}
                         for c in CLASS_SYNONYMS]}


def _global_brightness(t: str):
    """A brightness change to the whole image (no class named), else None."""
    if not _GLOBAL_RE.search(t) or not _BRIGHTNESS_RE.search(t) or _EXCEPT_RE.search(t) or _find_classes(t):
        return None
    return _every_class("brightness", _free_direction(t, "brightness"), _strength_in(t))


_HIDE_ALL_RE = re.compile(r"\b(?:hide|remove|get rid of|lose|drop|clear|fade out|kill|make invisible)\b"
                          r"|\b(?:go away|disappear|vanish|be gone|be hidden)\b")


def _hide_everything_but(t: str):
    """The classes kept by "hide everything but X" / "everything except X
    should go away" -- show_only X -- else None."""
    match = _EXCEPT_RE.search(t)
    if not match or not _HIDE_ALL_RE.search(t):
        return None
    keep = _find_classes(t[match.end():])
    return keep or None


def parse_command_rule(text: str) -> dict:
    """`_parse_command_rule`, refusing "everything except X" unless it parsed
    as show_only: the grammar has no "every class but", and dropping the
    "except" turned "everything except the heart semi transparent" into
    "less heart" (2026-11-15 session)."""
    t = _normalise_text(text)
    whole = _global_brightness(t)
    if whole:
        return whole
    keep = _hide_everything_but(t)
    if keep:
        return {"target": keep[0] if len(keep) == 1 else keep, "attribute": "opacity",
                "direction": "show_only", "strength": None}
    cmd = _parse_command_rule(text)
    if _EXCEPT_RE.search(t):
        subs = cmd["compound"] if isinstance(cmd.get("compound"), list) else [cmd]
        if not all(s.get("direction") in ("show_only", "reset") for s in subs):
            raise ValueError(f"could not parse {text!r}: 'everything except' needs the language model")
    return cmd


def _parse_command_rule(text: str) -> dict:
    """Text -> command, without a language model.

    The fixed grammar (`COMMAND_REFERENCE`) parses exactly as before; everyday
    phrasings ("add bones", "set the spleen to high", "the aorta is
    dominating the view, pull it back", "darken langs extremely") go through
    `_parse_free_clause`. A sentence is split into clauses (commas, "and",
    "but"); every clause must parse, or the whole command is refused rather
    than silently dropping part of what was said."""
    t = _normalise_text(text)

    _check_retired(t)

    # A reset word resets everything, unless a clause pairs it with classes
    # ("revert the skeleton"): then that clause resets those classes and the
    # other clauses parse as usual ("..., instead darken the lungs").
    reset_clauses = None
    if _is_reset(t):
        reset_clauses = _split_clauses(t)
        if not any(_is_reset(c) and _find_classes(c) for c in reset_clauses):
            return {"target": None, "attribute": None, "direction": "reset", "strength": None}

    if reset_clauses is not None:
        clauses = reset_clauses
    else:
        camera = _parse_camera(t)
        if camera:
            return camera

        see_purpose = _parse_see_purpose(t)
        if see_purpose:
            return see_purpose
        t = _PURPOSE_RE.sub("", t) or t
        show_only = _parse_show_only(t)
        if show_only:
            return show_only

        clauses = _split_clauses(t)
    subcommands, previous = [], None
    for clause in clauses:
        if _is_reset(clause) and _find_classes(clause):
            parsed = [_class_reset(_find_classes(clause))]
        elif reset_clauses is not None and _parse_show_only(clause):
            parsed = [_parse_show_only(clause)]
        else:
            parsed = (_parse_also_show(clause) or _parse_grammar_clause(clause)
                      or _parse_free_clause(clause, previous))
        if not parsed and subcommands and subcommands[-1]["direction"] == "reset" and _is_class_list(clause):
            # "reset the lungs and the liver": a bare class list continues the reset.
            last = subcommands[-1]["target"]
            last = last if isinstance(last, list) else [last]
            subcommands[-1] = _class_reset(last + [c for c in _find_classes(clause) if c not in last])
            continue
        if not parsed and subcommands and _is_class_list(clause):
            # "add liver and lungs", "darken the liver and the heart": a bare
            # class list gets the previous clause's direction, attribute,
            # strength (or level).
            parsed = [{**subcommands[-1], "target": c} for c in _find_classes(clause)]
        if not parsed:
            if len(clauses) > 1:
                raise ValueError(f"could not parse clause {clause!r} in compound command: {text!r}")
            raise ValueError(f"rule parser cannot parse: {text!r}")
        subcommands.extend(parsed)
        previous = parsed[-1]["target"]
        if isinstance(previous, list):
            previous = previous[-1]
    # "the heart is too strong, tone it down" says one thing twice; a
    # modifier in either clause ("..., dim them heavily") wins over the
    # default strength.
    unique = []
    for sub in subcommands:
        same = next((k for k, u in enumerate(unique) if (u["target"], u["attribute"], u["direction"])
                     == (sub["target"], sub["attribute"], sub["direction"])), None)
        if same is None:
            unique.append(sub)
        elif unique[same].get("strength") == "moderately" and sub.get("strength") not in (None, "moderately"):
            unique[same] = {**unique[same], "strength": sub["strength"]}
    return unique[0] if len(unique) == 1 else {"compound": unique}


def parse_command_with_meta(text: str, parser: str = "rule", model: str = DEFAULT_LLM_MODEL):
    """`parse_command`, plus which parser actually produced the command.

    `parse_command_llm` falls back to the rule parser whenever Ollama is
    unreachable or answers with an invalid schema, and only says so on the
    server's stdout -- so a viewer with the llm toggle on could show a rule
    parse and call it an LLM one. Returns `(cmd, meta)` with meta =
    {"parser_requested", "parser_used", "parser_fallback"}, where
    `parser_fallback` is the reason string when llm was asked for and rule
    answered, and None otherwise. Hybrid adds "normalized", "uncovered",
    "parse_ms", "understood" and "parse_warning" (see parse_command_hybrid)."""
    meta = {"parser_requested": parser, "parser_used": parser, "parser_fallback": None}
    if parser == "hybrid":
        cmd, hmeta = parse_command_hybrid(text, model=model)
        return cmd, {"parser_requested": "hybrid", "parser_used": hmeta["path"],
                     "parser_fallback": hmeta["fallback"], "normalized": hmeta["normalized"],
                     "uncovered": hmeta["uncovered"], "parse_ms": hmeta["parse_ms"],
                     "understood": hmeta["understood"], "parse_warning": hmeta["warning"]}
    if parser != "llm":
        return parse_command_rule(text), meta

    reasons = []
    cmd = parse_command_llm(text, model=model, _on_fallback=reasons.append)
    if reasons:
        meta["parser_used"] = "rule"
        meta["parser_fallback"] = reasons[0]
    return cmd, meta


def _peak_center_hu(params: np.ndarray, i: int) -> float:
    return peak_internal(params, i)["center"]


# Keep retired direct-application names working, while anatomical targets use
# the same centres and widths as their transfer peaks.
CLASS_HU = {**TISSUE_HU, **ANATOMICAL_CENTRES_HU}
CLASS_BANDS = {**TISSUE_BANDS, **{
    name: (centre - width, centre + width)
    for name, centre in ANATOMICAL_CENTRES_HU.items()
    for width in (ANATOMICAL_WIDTHS_HU[name],)
}}

_LEGACY_APPLY_PEAK_INDEX = {"bone": 3, "spongy": 2, "fat": 1, "air": 0}


def _class_peak_index(params: np.ndarray, tissue: str):
    """The peak `_find_or_create_peak` would change for `tissue`, or None
    when no peak is near enough (it would reseed one)."""
    if tissue in _LEGACY_APPLY_PEAK_INDEX:
        return _LEGACY_APPLY_PEAK_INDEX[tissue]
    distances = [abs(_peak_center_hu(params, i) - CLASS_HU[tissue]) for i in range(N_PEAKS)]
    idx = int(np.argmin(distances))
    return idx if distances[idx] <= NEAR_THRESHOLD_HU else None


def _find_or_create_peak(params: np.ndarray, tissue: str):
    """Nearest peak to the tissue's HU; reseed the weakest peak if none is near."""
    target_hu = CLASS_HU[tissue]
    idx = _class_peak_index(params, tissue)
    params = params.copy()
    if idx is None:
        heights = [peak_internal(params, i)["height"] for i in range(N_PEAKS)]
        idx = int(np.argmin(heights))
        base = idx * PARAMS_PER_PEAK
        params[base + 0] = _from_range(target_hu, *CENTER_RANGE)
        params[base + 1] = _from_range(80.0, *WIDTH_RANGE)
        params[base + 2] = _from_unit(0.05)
    return params, idx


LEVEL_WORDS = {"low": 0.15, "medium": 0.5, "high": 0.85}

ATTRIBUTE_PARAM_INDEX = {"opacity": 2, "width": 1, "brightness": (3, 4, 5), "center": 0}


def _asymptotic_step(current_ext: float, direction: str, delta: float) -> float:
    # Move a fraction of the remaining headroom to the +1/-1 bound, not a
    # fixed absolute amount -- generalizes the height-only fix (a fixed step
    # saturated almost any starting value in one command) to any attribute
    # stored in the same normalized external [-1, 1] encoding.
    if direction == "increase":
        return current_ext + delta * (1.0 - current_ext)
    return current_ext - delta * (current_ext + 1.0)


def _center_band_clip(ext_value: float, tissue: str) -> float:
    # A center shift must stay within the target tissue's own HU band --
    # otherwise repeated shifts could walk a peak out of its own tissue
    # entirely and into a neighboring one's territory, silently.
    lo_hu, hi_hu = CLASS_BANDS[tissue]
    lo_ext = _from_range(lo_hu, *CENTER_RANGE)
    hi_ext = _from_range(hi_hu, *CENTER_RANGE)
    return float(np.clip(ext_value, lo_ext, hi_ext))


def apply_command(cmd: dict, params: np.ndarray, reset_params=None) -> np.ndarray:
    """`cmd` applied to `params`. "reset" returns `reset_params` (the viewer's
    start TF for its task version), `default_params()` when not given; a
    "reset" with a class target restores only that class's peak from it."""
    if "compound" in cmd:
        # Multiple tissues set to different absolute levels in one utterance
        # ("high opacity spongy, low opacity bone") -- fold each sub-command
        # through this same function in sequence. Not a search target: an
        # absolute multi-tissue assignment isn't something to hill-climb.
        for sub in cmd["compound"]:
            params = apply_command(sub, params, reset_params)
        return params

    params = params.copy()

    if cmd["direction"] == "reset":
        reference = default_params() if reset_params is None else np.array(reset_params, dtype=np.float64)
        if cmd.get("target") is None:
            return reference
        # A class reset ("revert the skeleton") restores that class's peak and
        # nothing else. The class's slot can differ between the two TFs (a
        # command reseeded a peak for it, or the reset TF has none near), so
        # every slot holding the class in either one goes back.
        targets = cmd["target"] if isinstance(cmd["target"], list) else [cmd["target"]]
        for tissue in targets:
            for idx in {_class_peak_index(params, tissue), _class_peak_index(reference, tissue)} - {None}:
                peak = slice(idx * PARAMS_PER_PEAK, (idx + 1) * PARAMS_PER_PEAK)
                params[peak] = reference[peak]
        return params

    if cmd["direction"] == "show_only":
        targets = cmd["target"] if isinstance(cmd["target"], list) else [cmd["target"]]
        target_idxs = set()
        for tissue in targets:
            params, idx = _find_or_create_peak(params, tissue)
            target_idxs.add(idx)
        for idx in target_idxs:
            # A wide peak still has real opacity reaching into a neighbour's
            # HU range, so boosting it alone lights up other tissue too --
            # cap (never widen) so an already-narrow peak is untouched.
            base = idx * PARAMS_PER_PEAK
            current_width = peak_internal(params, idx)["width"]
            shown_width = SHOW_ONLY_MAX_WIDTH_HU if tissue == "bone" else min(
                current_width, SHOW_ONLY_MAX_WIDTH_HU)
            params[base + 1] = _from_range(shown_width, *WIDTH_RANGE)
        for i in range(N_PEAKS):
            b = i * PARAMS_PER_PEAK
            params[b + 2] = _from_unit(0.7 if i in target_idxs else 0.0)
        return params

    if cmd["attribute"] == "brightness":
        return _apply_brightness(cmd, params, reset_params)

    params, idx = _find_or_create_peak(params, cmd["target"])
    base = idx * PARAMS_PER_PEAK
    indices = ATTRIBUTE_PARAM_INDEX[cmd["attribute"]]
    if isinstance(indices, int):
        indices = (indices,)

    if cmd["direction"] == "set":
        if cmd["attribute"] == "center":
            raise ValueError("center has no absolute 'set' -- only increase/decrease")
        new_ext = _from_unit(LEVEL_WORDS[cmd["level"]])
        for offset in indices:
            params[base + offset] = new_ext
        return params

    delta = STRENGTH_WORDS[cmd["strength"] or "moderately"]
    for offset in indices:
        new_ext = _asymptotic_step(float(params[base + offset]), cmd["direction"], delta)
        if cmd["attribute"] == "center":
            new_ext = _center_band_clip(new_ext, cmd["target"])
        params[base + offset] = float(np.clip(new_ext, -1.0, 1.0))
    return params


def _apply_brightness(cmd: dict, params: np.ndarray, reset_params=None) -> np.ndarray:
    """A brightness command on the class's peak, along its own hue.

    Stepping each rgb channel on its own (`_asymptotic_step`) toward 1 turns
    a red heart pink, then white, and nothing stopped a darkening at black.
    Here the luminance takes the step the channels used to take -- the
    channels' asymptotic step moves luminance the same way, it is linear --
    and `hue.scale_hue` puts the colour's hue (the reference's when the
    colour is too dark to have one) at that luminance. A darkening stops at
    `hue.darkening_floor`, as the policy path's colour guard does. The
    reference is the class's colour in `reset_params` (the viewer's start
    TF), `default_params()` when not given."""
    reference_params = default_params() if reset_params is None else np.asarray(reset_params, dtype=np.float64)
    params, idx = _find_or_create_peak(params, cmd["target"])
    base = idx * PARAMS_PER_PEAK
    before = np.asarray(peak_internal(params, idx)["rgb"], dtype=np.float64)
    ref_idx = _class_peak_index(reference_params, cmd["target"])
    reference = (before if ref_idx is None
                 else np.asarray(peak_internal(reference_params, ref_idx)["rgb"], dtype=np.float64))
    level = hue.luminance(before)
    if cmd["direction"] == "set":
        target = LEVEL_WORDS[cmd["level"]]
    else:
        delta = STRENGTH_WORDS[cmd["strength"] or "moderately"]
        target = level + delta * (1.0 - level) if cmd["direction"] == "increase" else level * (1.0 - delta)
    if target < level:
        target = max(target, hue.darkening_floor(reference, before))
    rgb = hue.scale_hue(hue.hue_source(before, reference), target)
    params[base + 3:base + 6] = np.clip(_from_unit(rgb), -1.0, 1.0)
    return params


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# A llama-server with n-gram speculative decoding (`tools/llm_server.py`,
# started by `make llm`/`make run` on Linux) answers the same request in
# ~103 ms instead of Ollama's ~185 ms (median, qwen2.5:7b, RTX 5080), with
# byte-identical answers on all 185 parser-eval phrases: greedy decoding
# verifies every drafted token (2026-11-26). Ollama cannot pass the flags.
# Used when it serves the requested model; Ollama otherwise (and on macOS).
# LLM_BACKEND=ollama turns it off.
LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:11436")
LLM_BACKEND = os.environ.get("LLM_BACKEND", "auto")  # "auto" | "ollama"
LLAMA_PROBE_INTERVAL_S = 30.0   # how long a probe result is trusted
_LLAMA_PROBE = {"model": None, "checked": None}
VALID_DIRECTIONS = {"increase", "decrease", "show_only", "reset"}
VALID_STRENGTHS = set(STRENGTH_WORDS) | {None}
VALID_LEVELS = set(LEVEL_WORDS)
VALID_CAMERA_ACTIONS = {
    "rotate": {"left", "right"},
    "tilt": {"up", "down"},
    "zoom": {"in", "out"},
}
VALID_CAMERA_STRENGTHS = set(STRENGTH_WORDS)  # camera strength has no null case, unlike top-level strength (reset/show_only)
LLM_FORMAT = "schema"  # "schema": constrained decoding to command_schema(); "json": any JSON
THINKING_MODEL_PREFIXES = ("qwen3", "deepseek-r1", "magistral", "gpt-oss")


def command_schema() -> dict:
    """JSON schema of every answer shape, for Ollama's constrained decoding.
    Validation after decoding stays (_validate_cmd): the schema only keeps
    the model from producing shapes that can never be right."""
    cls = {"enum": list(CLASS_SYNONYMS)}
    strength = {"enum": ["slightly", "moderately", "strongly", None]}
    single = {"type": "object", "properties": {
        "target": {"anyOf": [cls, {"type": "array", "items": cls}, {"type": "null"}]},
        "attribute": {"enum": ["opacity", "width", "brightness", "center", None]},
        "direction": {"enum": ["increase", "decrease", "show_only", "reset", "set"]},
        "strength": strength,
        "level": {"enum": ["low", "medium", "high"]},
    }, "required": ["target", "attribute", "direction"]}
    compound = {"type": "object", "properties": {"compound": {"type": "array", "items": single, "minItems": 1}},
                "required": ["compound"]}
    camera = {"type": "object", "properties": {"camera": {"type": "object", "properties": {
        "action": {"enum": ["rotate", "tilt", "zoom"]},
        "direction": {"enum": ["left", "right", "up", "down", "in", "out"]},
        "strength": {"enum": ["slightly", "moderately", "strongly"]},
    }, "required": ["action", "direction", "strength"]}}, "required": ["camera"]}
    none = {"type": "object", "properties": {"none": {"type": "boolean"}}, "required": ["none"]}
    return {"anyOf": [single, compound, camera, none]}


def _validate_camera_cmd(obj) -> bool:
    if not isinstance(obj, dict) or set(obj.keys()) != {"camera"}:
        return False
    cam = obj["camera"]
    if not isinstance(cam, dict) or set(cam.keys()) != {"action", "direction", "strength"}:
        return False
    if cam["action"] not in VALID_CAMERA_ACTIONS:
        return False
    if cam["direction"] not in VALID_CAMERA_ACTIONS[cam["action"]]:
        return False
    if cam["strength"] not in VALID_CAMERA_STRENGTHS:
        return False
    return True


def _class_synonym_lines() -> str:
    # Generated from CLASS_SYNONYMS so the LLM and the rule parser can never
    # drift onto different anatomical vocabularies.
    lines = []
    for cls, phrases in CLASS_SYNONYMS.items():
        aliases = [p for p in phrases if p != cls]
        lines.append(f'- "{cls}": also called {", ".join(aliases)}' if aliases else f'- "{cls}"')
    return "\n".join(lines)


def _cue_lines() -> str:
    lines = []
    for entry in _LEX["phrases"]:
        fields = ", ".join(f"{k} {v}" for k, v in entry["sets"].items())
        lines.append(f"- {', '.join(_json.dumps(p) for p in entry['say'])}: {fields}")
    return "\n".join(lines)


_SYSTEM_PROMPT = f"""You convert one spoken instruction about a volume-rendering \
transfer function into strict JSON, nothing else.

Anatomical classes, with the words people actually use for them -- map any of
these back to the exact class name on the left, never invent a different one:
{_class_synonym_lines()}

Promoted anatomy has dedicated classes: heart/cardiac, liver, kidney(s)/renal,
and spleen. "vessels" includes vessel, aorta, and vena cava. "soft" covers
unpromoted organs and muscle. "fat", "air" and "spongy" are not supported.

Phrases people use, and the command fields they mean (strength "moderately"
unless the phrase or a modifier says otherwise):
{_cue_lines()}

Output schema -- the usual case is a single command:
{{"target": "<class>|[<class>, ...]|null", "attribute": "opacity"|"width"|"brightness"|"center"|null,
 "direction": "increase"|"decrease"|"show_only"|"reset",
 "strength": "slightly"|"moderately"|"strongly"|null}}

"attribute" is usually "opacity", but can also be "width" (how spread out /
sharp a class's peak is -- "sharpen"/"soften" mean decrease/increase width),
"brightness" (how light/dark a class's color is -- "brighten"/"darken" mean
increase/decrease), or "center" (where in Hounsfield space the peak sits --
"shift up"/"shift down" mean increase/decrease). These follow the same
increase/decrease/strength shape as opacity.

"target" is a list only for "show_only" when the user names more than one
class ("show skeleton and lungs" -> target: ["skeleton", "lungs"]).

direction is from the user's goal, not their wording: if something is missing,
faint, invisible, or needs more presence, that is "increase" (more of it should
be visible) even if the sentence itself sounds negative ("barely there" ->
increase). If something is hiding, dominating, or should be reduced, that is
"decrease".

"so I can see X", "I want to see X behind ...", "the front / outside / skin /
body is in the way" name what the user wants to see: that is X "increase"
(opacity), even when the sentence asks to make something unnamed more
transparent ("make the front more translucent so I can see the bones" ->
target "skeleton", direction "increase"). When the sentence names the class to
reduce as well ("less soft tissue so I can see the bones"), answer that.

Never output numeric values. "reset" has attribute=null, strength=null. With
target=null it resets everything ("reset", "start over"); with a class target
it resets only that class ("revert the skeleton", "put the liver back") and can
be a sub-command of a compound ("revert the skeleton, instead darken the lungs"
-> a skeleton reset plus a lungs brightness decrease).
"show_only" has strength=null.

strength comes from the user's modifier words: "a bit", "a little", "slightly"
-> "slightly"; "a lot", "much", "very", "extremely", "completely" ->
"strongly"; no modifier -> "moderately". "add X" means increase X.

The four directions above are the only ones that exist. There is no "hide"
direction: hiding a class completely is "decrease" with strength "strongly",
and showing only some classes is "show_only" naming the ones to keep.

When the user gives two or more instructions in one sentence, respond with a
compound command instead: a list of single-class sub-commands, each either a
relative change (with "direction": "increase"|"decrease" and "strength", like
the single-command shape above) or an absolute level (with "direction": "set"
and a "level" field instead of "strength") -- never mix "strength" and
"level" in the same sub-command:
{{"compound": [
  {{"target": "skeleton", "attribute": "opacity", "direction": "increase", "strength": "moderately"}},
  {{"target": "soft", "attribute": "opacity", "direction": "decrease", "strength": "slightly"}}
]}}
{{"compound": [
  {{"target": "vessels", "attribute": "opacity", "direction": "set", "level": "high"}},
  {{"target": "skeleton", "attribute": "opacity", "direction": "set", "level": "low"}}
]}}
"level" is "low"|"medium"|"high" -- an absolute target, not a relative change.
"center" never takes an absolute "set"/"level" -- only increase/decrease.

Camera movement is a completely separate command shape, not a variant of
the schema above -- it has no class target at all:
{{"camera": {{"action": "rotate"|"tilt"|"zoom",
 "direction": "left"|"right" (rotate) | "up"|"down" (tilt) | "in"|"out" (zoom),
 "strength": "slightly"|"moderately"|"strongly"}}}}
Use this whenever the user wants to change the viewing angle or zoom level,
not the transfer function itself (e.g. "look from the other side", "zoom in").

Examples:
- "show more liver" -> canonical target "liver"
- "hide the kidneys" -> canonical target "kidneys"
- "brighten the spleen" -> canonical target "spleen"
- "show heart" -> canonical target "heart"
- "reduce aorta" -> canonical target "vessels"
- "make the front more translucent so I can see the bones" -> target "skeleton",
  direction "increase" (the bones are what to see; "the front" is no class)

If the input is not an instruction about the rendering at all -- small talk,
a filler word, a fragment the speech recogniser picked up ("thank you",
"okay", "bye", "you") -- respond {{"none": true}}. Never guess a command for it,
and never answer "reset" unless the user asks to reset, revert or start over.

Respond with JSON only, no prose."""


_STRENGTH_ALIASES = {"slight": "slightly", "little": "slightly", "a bit": "slightly", "a little": "slightly",
                     "moderate": "moderately", "medium": "moderately", "normal": "moderately",
                     "strong": "strongly", "very": "strongly", "extremely": "strongly", "extreme": "strongly",
                     "a lot": "strongly", "much": "strongly", "completely": "strongly"}


def _repair_single(obj, text: str):
    """Fill in what a near-miss answer left out, the way the prompt defines
    it: a missing strength (null for show_only/reset, else the text's own
    modifier), a null attribute on a relative change ("opacity"), and a
    strength word outside the schema ("extremely" -> "strongly")."""
    if not isinstance(obj, dict) or "camera" in obj:
        return obj
    obj = dict(obj)
    direction = obj.get("direction")
    # A one-class list on a single-class command ("organs without the
    # skeleton" -> target ["skeleton"] on a decrease) is that class.
    if direction != "show_only" and isinstance(obj.get("target"), list) and len(obj["target"]) == 1:
        obj["target"] = obj["target"][0]
    if direction == "set":
        obj.pop("strength", None)
        if obj.get("attribute") is None:
            obj["attribute"] = "opacity"
        return obj
    if direction in ("show_only", "reset"):
        obj["strength"] = None
        obj.setdefault("attribute", None)
        if direction == "reset":
            obj["attribute"] = None  # a reset restores the whole peak, not one attribute
        return obj
    if direction in ("increase", "decrease"):
        if obj.get("attribute") is None:
            obj["attribute"] = "opacity"
        strength = obj.get("strength")
        if strength not in STRENGTH_WORDS:
            obj["strength"] = _STRENGTH_ALIASES.get(str(strength).lower()) if strength else None
            if obj["strength"] is None:
                obj["strength"] = _strength_in(_normalise_text(text))
    return obj


def _complete_everything_except(subs, text: str):
    """"Make everything except the heart semi transparent": the model lists
    the other classes and tends to forget one (soft tissue). When the text
    says "everything except X" and the answer is one change to several
    classes, none of them X, that change goes to every class but X."""
    t = _normalise_text(text)
    match = _EXCEPT_RE.search(t)
    if not match or len(subs) < 2 or not all(isinstance(s, dict) for s in subs):
        return subs
    shape = {(s.get("attribute"), s.get("direction"), s.get("strength")) for s in subs}
    excluded = set(_find_classes(t[match.end():]))
    if len(shape) != 1 or not excluded or any(s.get("target") in excluded for s in subs):
        return subs
    if any(s.get("direction") not in ("increase", "decrease") for s in subs):
        return subs
    template = subs[0]
    return [{**template, "target": c} for c in CLASS_SYNONYMS if c not in excluded]


def _is_reset_everything(obj) -> bool:
    return isinstance(obj, dict) and obj.get("direction") == "reset" and not obj.get("target")


def _repair_cmd(obj, text: str):
    if isinstance(obj, dict) and isinstance(obj.get("compound"), list):
        subs = obj["compound"]
        # "focus on the heart, hide everything else": qwen2.5:7b adds a
        # target-less reset to the show_only. Hiding the rest is what
        # show_only means; a full reset there would undo it.
        if any(isinstance(s, dict) and s.get("direction") == "show_only" for s in subs):
            subs = [s for s in subs if not _is_reset_everything(s)] or subs
        subs = _complete_everything_except(subs, text)
        return {"compound": [_repair_single(sub, text) for sub in subs]}
    if isinstance(obj, dict) and obj.get("direction") == "set":
        return {"compound": [_repair_single(obj, text)]}
    if (isinstance(obj, dict) and obj.get("target") is None and obj.get("attribute") == "brightness"
            and obj.get("direction") in ("increase", "decrease")):
        # "the picture is too dark overall": no class -> the whole image.
        strength = _repair_single(obj, text)["strength"]
        return _every_class("brightness", obj["direction"], strength)
    return _repair_single(obj, text)


def _command_targets(cmd) -> list:
    subs = cmd["compound"] if isinstance(cmd, dict) and "compound" in cmd else [cmd]
    targets = []
    for sub in subs:
        target = sub.get("target") if isinstance(sub, dict) else None
        targets.extend(target if isinstance(target, list) else [target] if target else [])
    return targets


def _ungrounded_reason(cmd, text: str):
    """Why `cmd` is not supported by the words of `text`, or None. The model
    turned speech-recognition noise into commands ("bye" -> reset, "you" ->
    more skeleton); a command is only kept when every class it changes is
    named in the text and a reset was actually asked for."""
    t = _normalise_text(text)
    subs = cmd["compound"] if isinstance(cmd, dict) and isinstance(cmd.get("compound"), list) else [cmd]
    if any(isinstance(sub, dict) and sub.get("direction") == "reset" for sub in subs) and not _is_reset(t):
        return "reset without a reset word"
    named = set(_find_classes(t)) | set(_fuzzy_classes(t))
    if _EXCEPT_RE.search(t) or (_GLOBAL_RE.search(t) and set(_command_targets(cmd)) == set(CLASS_SYNONYMS)):
        named |= set(CLASS_SYNONYMS)   # "everything except X", "the whole image" name all the others
    missing = [c for c in _command_targets(cmd) if c not in named]
    if missing:
        return f"target(s) {missing} not named in the text"
    return None


def _validate_set_cmd(obj) -> bool:
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != {"target", "attribute", "direction", "level"}:
        return False
    if obj["direction"] != "set":
        return False
    if obj["attribute"] == "center":
        return False
    if not isinstance(obj["target"], str) or obj["target"] not in CLASS_SYNONYMS:
        return False
    if obj["level"] not in VALID_LEVELS:
        return False
    return True


def _validate_relative_cmd(obj) -> bool:
    # A compound sub-command's relative-change shape -- same fields as a
    # top-level single command, but restricted to increase/decrease (a class
    # reset is `_validate_class_reset_cmd`; no show_only/null target inside a
    # compound).
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != {"target", "attribute", "direction", "strength"}:
        return False
    if obj["direction"] not in ("increase", "decrease"):
        return False
    if not isinstance(obj["target"], str) or obj["target"] not in CLASS_SYNONYMS:
        return False
    if obj["strength"] not in STRENGTH_WORDS:
        return False
    return True


def _validate_class_reset_cmd(obj) -> bool:
    # "revert the skeleton": a reset of named classes, the only reset a
    # compound may hold (a full reset would undo the other sub-commands).
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != {"target", "attribute", "direction", "strength"}:
        return False
    if obj["direction"] != "reset" or obj["attribute"] is not None or obj["strength"] is not None:
        return False
    targets = obj["target"] if isinstance(obj["target"], list) else [obj["target"]]
    return bool(targets) and all(isinstance(t, str) and t in CLASS_SYNONYMS for t in targets)


def _validate_single_cmd(obj) -> bool:
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != {"target", "attribute", "direction", "strength"}:
        return False
    if obj["direction"] not in VALID_DIRECTIONS:
        return False
    if obj["direction"] == "reset" and obj["target"] is not None:
        return _validate_class_reset_cmd(obj)
    if obj["direction"] == "show_only":
        targets = obj["target"] if isinstance(obj["target"], list) else [obj["target"]]
        if not targets or any(t is None or t not in CLASS_SYNONYMS for t in targets):
            return False
    else:
        if obj["target"] is not None and (not isinstance(obj["target"], str) or obj["target"] not in CLASS_SYNONYMS):
            return False
        if obj["direction"] == "increase" or obj["direction"] == "decrease":
            if obj["target"] is None:
                return False
    if obj["strength"] not in VALID_STRENGTHS:
        return False
    return True


def _normalise_cmd(obj):
    """A compound of one sub-command is that sub-command.

    `parse_command_rule` already folds a single clause this way, but the LLM
    frequently wraps one clause in a compound regardless of the prompt. Left
    alone, the same instruction reaches `goals.goal_from_command` in two
    different shapes depending on which parser produced it.
    """
    if isinstance(obj, dict) and set(obj.keys()) == {"compound"}:
        subs = obj["compound"]
        if isinstance(subs, list) and len(subs) == 1 and isinstance(subs[0], dict):
            return subs[0]
    return obj


def _validate_cmd(obj) -> bool:
    if isinstance(obj, dict) and set(obj.keys()) == {"compound"}:
        subs = obj["compound"]
        if not isinstance(subs, list) or not subs:
            return False
        # A one-clause compound is only a wrapper -- `_normalise_cmd` unwraps
        # it right after this -- so judge it as the command it will become.
        # Without this, "show only the lungs" (which qwen2.5:7b returns as a
        # single-element compound) failed validation, because a compound
        # sub-command may only be a set/relative clause, and the viewer fell
        # back to the rule parser on a parse that was already correct.
        if len(subs) == 1:
            return _validate_single_cmd(subs[0]) or _validate_set_cmd(subs[0]) \
                or _validate_relative_cmd(subs[0])
        return all(_validate_set_cmd(sub) or _validate_relative_cmd(sub) or _validate_class_reset_cmd(sub)
                   for sub in subs)
    if isinstance(obj, dict) and set(obj.keys()) == {"camera"}:
        return _validate_camera_cmd(obj)
    return _validate_single_cmd(obj)


LLM_LOG_PATH = "out/llm_requests.jsonl"


def jsonl_append(path: str, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(_json.dumps(row) + "\n")


def _log_llm_request(text, model, host, raw_response, parsed_cmd, final_cmd, fallback_reason):
    os.makedirs(os.path.dirname(LLM_LOG_PATH) or ".", exist_ok=True)
    jsonl_append(LLM_LOG_PATH, {
        "timestamp": _dt.datetime.now().isoformat(),
        "text": text,
        "model": model,
        "host": host,
        "raw_response": raw_response,
        "parsed_cmd": parsed_cmd,
        "final_cmd": final_cmd,
        "fell_back": fallback_reason is not None,
        "fallback_reason": fallback_reason,
    })


def llama_server_model(force: bool = False):
    """The model name the speculative llama-server serves, or None when it
    is not running (or LLM_BACKEND=ollama). Probed at most every
    LLAMA_PROBE_INTERVAL_S, so a server started later is picked up."""
    if LLM_BACKEND == "ollama":
        return None
    now = time.monotonic()
    checked = _LLAMA_PROBE["checked"]
    if not force and checked is not None and now - checked < LLAMA_PROBE_INTERVAL_S:
        return _LLAMA_PROBE["model"]
    model = None
    try:
        with urlopen(Request(f"{LLAMA_SERVER_URL}/v1/models"), timeout=0.5) as resp:
            data = _json.loads(resp.read().decode()).get("data") or []
        model = data[0].get("id") if data else None
    except (URLError, OSError, ValueError, AttributeError, IndexError, TypeError):
        model = None
    _LLAMA_PROBE.update(model=model, checked=now)
    return model


def _llama_server_generate(text: str, timeout: float = 30) -> str:
    """The same request as Ollama's (system prompt, user text, JSON schema,
    temperature 0) through llama-server's chat endpoint; the JSON text."""
    body = {"messages": [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": text}],
            "temperature": 0, "seed": 0, "max_tokens": 256, "cache_prompt": True}
    if LLM_FORMAT == "schema":
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "command", "schema": command_schema()}}
    else:
        body["response_format"] = {"type": "json_object"}
    req = Request(f"{LLAMA_SERVER_URL}/v1/chat/completions", data=_json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return _json.loads(resp.read().decode())["choices"][0]["message"]["content"]


def parse_command_llm(text: str, model: str = DEFAULT_LLM_MODEL, host: str = None,
                       _on_fallback=None) -> dict:
    # An explicit `host` means that Ollama; otherwise the speculative
    # llama-server when it serves `model`, falling back to Ollama.
    if host is None and llama_server_model() == model:
        try:
            raw_response = _llama_server_generate(text)
            cmd = _json.loads(raw_response)
        except (URLError, OSError, ValueError, KeyError, IndexError) as exc:
            print(f"[llm-parser] llama-server failed ({exc}); using Ollama")
            _LLAMA_PROBE.update(model=None, checked=time.monotonic())
        else:
            # Outside the try: a refusal (ValueError) is an answer, not a server failure.
            return _finish_llm_parse(text, model, LLAMA_SERVER_URL, raw_response, cmd, _on_fallback)
    # `host` defaults at call time, not at import time, so a test (or a
    # deployment) that points OLLAMA_HOST somewhere else is honoured by
    # callers that never pass it explicitly.
    host = host if host is not None else OLLAMA_HOST
    request = {
        "model": model,
        "system": _SYSTEM_PROMPT,
        "prompt": text,
        "format": command_schema() if LLM_FORMAT == "schema" else "json",
        "stream": False,
        # Keep the model resident between commands -- Ollama's default 5-minute
        # idle unload means any gap between commands pays an 8-10s reload cost
        # on the next one, which is what made this feel slow in practice.
        "keep_alive": "30m",
        # Parsing must be reproducible: the same instruction has to produce the
        # same command every time, or the viewer answers a retry differently
        # and a parser evaluation cannot be repeated. Ollama's default is 0.8,
        # which made the same phrase parse correctly on one run and wrongly on
        # the next -- two of the seven "failures" in the first evaluation of
        # this parser were only sampling noise.
        "options": {"temperature": 0, "seed": 0},
    }
    if model.startswith(THINKING_MODEL_PREFIXES):
        # Thinking adds seconds of hidden tokens to a one-line answer.
        request["think"] = False
    body = _json.dumps(request).encode()
    req = Request(f"{host}/api/generate", data=body,
                   headers={"Content-Type": "application/json"})
    try:
        # 30s, not 10s: a cold start (first request after idle-unload, or the
        # very first request of a session) can take ~8-10s on its own before
        # generation even begins -- a tight timeout risked silently falling
        # back to the rule parser on exactly the requests keep_alive can't
        # help (the first one).
        with urlopen(req, timeout=30) as resp:
            raw = _json.loads(resp.read().decode())
        raw_response = raw["response"]
        cmd = _json.loads(raw_response)
    except (URLError, OSError, ValueError, KeyError) as exc:
        print(f"[llm-parser] falling back to rule parser: {exc}")
        reason = f"request failed: {exc}"
        if _on_fallback:
            _on_fallback(reason)
        try:
            final = parse_command_rule(text)
        except ValueError:
            _log_llm_request(text, model, host, None, None, None, reason)
            raise
        _log_llm_request(text, model, host, None, None, final, reason)
        return final
    return _finish_llm_parse(text, model, host, raw_response, cmd, _on_fallback)


def _finish_llm_parse(text, model, host, raw_response, cmd, _on_fallback):
    """Normalise, validate and log the model's answer `cmd`; the rule parser
    answers when it is unusable. Shared by the Ollama and llama-server paths."""
    # The model sometimes echoes an alias ("bones") instead of the canonical
    # class name ("skeleton") despite the prompt asking it not to -- normalize
    # through the same synonym table the rule parser uses (`_find_class`)
    # before validating, rather than discarding an otherwise-correct answer
    # over a naming mismatch. Applies to a plain string target, each entry of
    # a list target (multi-class show_only), and each sub-command's target
    # inside a compound command. A retired class word (fat/air/spongy) has no
    # entry in CLASS_SYNONYMS, so it normalizes to itself, fails validation
    # below, and falls back to the rule parser -- which rejects it with the
    # same message `_check_retired` raises for the rule parser directly.
    def _normalize_target(value):
        if isinstance(value, str) and value not in CLASS_SYNONYMS:
            return _find_class(value) or value
        if isinstance(value, list):
            return [_normalize_target(v) for v in value]
        return value

    if isinstance(cmd, dict):
        if isinstance(cmd.get("compound"), list):
            for sub in cmd["compound"]:
                if isinstance(sub, dict) and "target" in sub:
                    sub["target"] = _normalize_target(sub["target"])
        elif "target" in cmd:
            cmd["target"] = _normalize_target(cmd["target"])

    # "Not an instruction" goes through the same fallback as every other
    # refusal: the rule parser refuses noise too, and answers what it knows.
    if isinstance(cmd, dict) and cmd.get("none"):
        reason = "model: not an instruction"
    else:
        cmd = _repair_cmd(cmd, text)
        reason = None if _validate_cmd(cmd) else f"invalid schema: {cmd!r}"
    if reason is None:
        ungrounded = _ungrounded_reason(cmd, text)
        reason = f"ungrounded: {ungrounded}: {cmd!r}" if ungrounded else None
    if reason is not None:
        print(f"[llm-parser] falling back to rule parser: {reason}")
        try:
            final = parse_command_rule(text)
        except ValueError:
            _log_llm_request(text, model, host, raw_response, cmd, None, reason)
            if _on_fallback:
                _on_fallback(reason)
            raise
        _log_llm_request(text, model, host, raw_response, cmd, final, reason)
        if _on_fallback:
            _on_fallback(reason)
        return final

    # Validate first, then unwrap: a one-clause compound is checked as the
    # compound the model actually returned, and only then folded to the shape
    # the rule parser would have produced for the same sentence.
    cmd = _normalise_cmd(cmd)
    _log_llm_request(text, model, host, raw_response, cmd, cmd, None)
    return cmd


def _log_utterance(text, meta, cmd, error, start):
    meta["parse_ms"] = round((time.perf_counter() - start) * 1000, 1)
    # Best effort: a log that cannot be written must never fail a parse.
    try:
        os.makedirs(os.path.dirname(UTTERANCE_LOG_PATH) or ".", exist_ok=True)
        jsonl_append(UTTERANCE_LOG_PATH, {
            "timestamp": _dt.datetime.now().isoformat(), "text": text, **meta, "cmd": cmd, "error": error,
        })
    except OSError as exc:
        print(f"[hybrid-parser] could not write utterance log: {exc}")


def parse_command_hybrid(text: str, model: str = DEFAULT_LLM_MODEL):
    """The lexicon pipeline: normalize, answer with the rule parser when it
    parses and every word is accounted for, else ask the LLM (which falls back
    to the rule parser itself). Returns (cmd, meta) with meta = {"normalized",
    "uncovered", "path" ("rule"|"llm"), "fallback", "parse_ms", "understood"
    (describe_command), "warning" (LLM path only: clauses the answer seems to
    have dropped, see _missed_clauses; else None)}; raises
    ValueError (RetiredClassError for fat/air/spongy) when nothing parses."""
    start = time.perf_counter()
    normalized = lexicon.normalize(text, _LEX)
    meta = {"normalized": normalized, "uncovered": lexicon.uncovered_words(normalized, _LEX),
            "path": None, "fallback": None}
    rule_cmd = None
    try:
        rule_cmd = parse_command_rule(normalized)
    except RetiredClassError as exc:
        meta["path"] = "rejected"
        _log_utterance(text, meta, None, str(exc), start)
        raise
    except ValueError:
        pass
    if rule_cmd is not None and not meta["uncovered"]:
        meta["path"] = "rule"
        meta["understood"], meta["warning"] = describe_command(rule_cmd), None
        _log_utterance(text, meta, rule_cmd, None, start)
        return rule_cmd, meta

    # The LLM gets the raw text (normalization is tuned for the rule parser
    # and may rewrite a word the model would have understood). Its own
    # fallback parses that raw text, so when it falls back, our rule parse of
    # the normalized text is the better answer.
    reasons = []
    try:
        cmd = parse_command_llm(text, model=model, _on_fallback=reasons.append)
    except ValueError as exc:
        reason = reasons[0] if reasons else str(exc)
        if rule_cmd is not None:
            meta["path"], meta["fallback"] = "rule", reason
            meta["understood"], meta["warning"] = describe_command(rule_cmd), None
            _log_utterance(text, meta, rule_cmd, None, start)
            return rule_cmd, meta
        meta["path"], meta["fallback"] = "rejected", reason
        message = (f"LLM offline and the rule parser cannot parse {text!r}"
                   if reason.startswith("request failed") else f"could not parse {text!r} ({reason})")
        _log_utterance(text, meta, None, message, start)
        raise ValueError(message) from exc
    if reasons and rule_cmd is not None:
        cmd = rule_cmd
    meta["path"] = "rule" if reasons else "llm"
    meta["fallback"] = reasons[0] if reasons else None
    meta["understood"] = describe_command(cmd)
    missed = _missed_clauses(cmd, normalized) if meta["path"] == "llm" else []
    meta["warning"] = ("may have missed: " + ", ".join(f"'{c}'" for c in missed)) if missed else None
    _log_utterance(text, meta, cmd, None, start)
    return cmd, meta


# Display names, as the viewer shows them (ANATOMY_CLASSES in static/app.js).
CLASS_LABEL = {name: name for name in anatomy.CANONICAL_CLASSES} | {"soft": "soft tissue"}
_STRENGTH_SAID = {"slightly": "a bit", "moderately": "", "strongly": "a lot"}  # "a bit more liver"
_VERB_STRENGTH_SAID = {"slightly": "slightly", "strongly": "a lot"}  # "darken the heart slightly"
ATTRIBUTE_SAID = {"center": "position"}


def _labels(target) -> list:
    targets = target if isinstance(target, list) else [target]
    return [CLASS_LABEL.get(t, str(t)) for t in targets]


def _and_list(words: list) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _describe_single(cmd: dict) -> str:
    direction, attribute = cmd.get("direction"), cmd.get("attribute")
    if direction == "reset":
        return "reset everything" if cmd.get("target") is None else f"reset the {_and_list(_labels(cmd['target']))}"
    target = _and_list(_labels(cmd.get("target")))
    if direction == "show_only":
        return f"show only {target}"
    if direction == "set":
        return f"{target} {ATTRIBUTE_SAID.get(attribute, attribute)} {cmd.get('level')}"
    said = _STRENGTH_SAID.get(cmd.get("strength"), "")
    up = direction == "increase"
    if attribute == "opacity":
        text = f"{'more' if up else 'less'} {target}"
        return f"{said} {text}" if said else text
    said = _VERB_STRENGTH_SAID.get(cmd.get("strength"), "")
    verb = {"brightness": ("brighten", "darken"), "width": ("soften", "sharpen")}.get(attribute)
    text = (f"{verb[0 if up else 1]} the {target}" if verb
            else f"shift the {target} {'up' if up else 'down'}")
    return f"{text} {said}" if said else text


def describe_command(cmd) -> str:
    """Short plain English for a parsed command ("darken the heart slightly",
    "show only liver and spleen", "more liver + less lungs"), so a listener can
    check what was understood."""
    if isinstance(cmd, dict) and isinstance(cmd.get("compound"), list):
        subs = cmd["compound"]
        shapes = {(s.get("attribute"), s.get("direction"), s.get("strength")) for s in subs if isinstance(s, dict)}
        if len(shapes) == 1 and len(subs) > 1:
            targets = [s.get("target") for s in subs]
            rest = [c for c in CLASS_SYNONYMS if c not in targets]
            if set(targets) <= set(CLASS_SYNONYMS) and len(rest) <= 1:
                # every class (but one): "brighten everything", "less everything except heart"
                said = _describe_single({**subs[0], "target": "everything"}).replace("the everything", "everything")
                return said + (f" except {CLASS_LABEL.get(rest[0], rest[0])}" if rest else "")
        return " + ".join(describe_command(sub) for sub in subs)
    if isinstance(cmd, dict) and isinstance(cmd.get("camera"), dict):
        cam = cmd["camera"]
        said = _STRENGTH_SAID.get(cam.get("strength"), "")
        return " ".join(w for w in (cam.get("action"), cam.get("direction"), said) if w)
    if isinstance(cmd, dict) and "direction" in cmd:
        return _describe_single(cmd)
    return str(cmd)


def _missed_clauses(cmd, normalized: str) -> list:
    """The clauses of `normalized` an LLM answer does not obviously cover.

    Heuristic: split like the rule parser (purpose clause dropped, then
    `_split_clauses`) and drop clauses that are only filler. Nothing is missed
    while the answer has at least as many sub-commands as there are clauses.
    Otherwise a clause counts as answered when a class it names (exactly or
    fuzzily) is a target of the answer, or -- for a camera answer -- when it
    parses to that same camera move; every other clause, including those
    naming no class, is reported."""
    t = _PURPOSE_RE.sub("", _normalise_text(normalized)) or _normalise_text(normalized)
    clauses = [c for c in _split_clauses(t) if _FILLER_RE.sub(" ", c).strip()]
    subs = cmd["compound"] if isinstance(cmd, dict) and isinstance(cmd.get("compound"), list) else [cmd]
    if len(subs) >= len(clauses):
        return []
    targets = set(_command_targets(cmd))
    missed = []
    for clause in clauses:
        named = _find_classes(clause) or _fuzzy_classes(clause)
        if any(c in targets for c in named):
            continue
        if not named and isinstance(cmd, dict) and "camera" in cmd and _parse_camera(clause) == cmd:
            continue
        missed.append(clause)
    return missed


def check_llm(model: str = DEFAULT_LLM_MODEL, host: str = None):
    """None when Ollama (or the speculative llama-server) answers and has
    `model`, else what is wrong."""
    if host is None and llama_server_model(force=True) == model:
        return None
    host = host if host is not None else OLLAMA_HOST
    try:
        with urlopen(Request(f"{host}/api/tags"), timeout=3) as resp:
            names = {m["name"] for m in _json.loads(resp.read().decode()).get("models", [])}
    except (URLError, OSError, ValueError) as exc:
        return f"Ollama not reachable at {host} ({exc}) -- start it with `ollama serve`"
    if model not in names and f"{model}:latest" not in names:
        return f"model {model!r} not pulled -- run `ollama pull {model}`"
    return None


def warm_llm(model: str = DEFAULT_LLM_MODEL, host: str = None) -> str:
    """Load the model now so the first voice command has no cold start;
    returns which backend will answer."""
    if host is None and llama_server_model(force=True) == model:
        # One real request also fills llama-server's prompt cache with the
        # system prompt, which every later request shares.
        _llama_server_generate("reset", timeout=60)
        return f"llama-server at {LLAMA_SERVER_URL}, speculative decoding"
    host = host if host is not None else OLLAMA_HOST
    body = _json.dumps({"model": model, "prompt": "", "keep_alive": "30m"}).encode()
    with urlopen(Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"}),
                 timeout=60) as resp:
        resp.read()
    return f"Ollama at {host}"
