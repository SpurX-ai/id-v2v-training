"""Detect generation loops without interpreting repeated text as visual evidence."""

import re


def has_serial_text_loop(raw, minimum_run=16):
    previous = None
    run = 0
    for prefix, digits in re.findall(r'"([A-Za-z]*)(\d+)"', raw):
        current = (prefix, int(digits))
        run = run + 1 if previous and current == (previous[0], previous[1] + 1) else 1
        if run >= minimum_run:
            return True
        previous = current
    return False


def has_repeated_string_loop(raw):
    # Require a long periodic run within one comma-separated string array.
    # The same logo recurring in separate frame observations is legitimate.
    recent = []
    previous_end = None
    for match in re.finditer(r'"((?:\\.|[^"\\])*)"', raw):
        if previous_end is None or raw[previous_end : match.start()].strip() != ",":
            recent = []
        recent.append(match.group(1))
        recent = recent[-64:]
        previous_end = match.end()
        for period in range(1, 9):
            span = max(24, 4 * period)
            if len(recent) < span:
                continue
            tail = recent[-span:]
            if all(value == tail[i % period] for i, value in enumerate(tail)):
                return True
    return False


REPEATED_TEXT_RETRY_PROMPT = (
    "The rejected output looped over the same text strings and never completed its JSON. "
    "Reinspect the SAME supplied full frames and crops, with one observation per supplied "
    "frame index. List each directly visible logo string only once per frame, with at "
    "most 8 distinct readable_logo_text entries. Do not fill in game titles, brands, "
    "numbers, or other text from memory. If more strings need checking, record the "
    "omitted regions in needs_review. If text is unclear, use [] and record uncertainty. "
    "Keep people and product variants distinct, and preserve the other requested fields. "
    "Return one concise, complete JSON object; do not repeat lists or continue sequences."
)


BOUNDED_ARRAY_RETRY_PROMPT = (
    "The repeated list is an object-description list, not necessarily a logo list. "
    "Bound every array in the response: at most 16 visible_objects per frame, "
    "8 readable_logo_text entries per frame, and 16 entries in each other array. "
    "Describe distinct physical instances using location and appearance rather than "
    "repeating the same noun phrase. Do not invent extra instances. If a crowd or "
    "many repeated products exceeds the bound, record that region and the unresolved "
    "instance count in needs_review instead of silently treating them as one identity. "
    "Keep every supplied frame index, including empty or unclear frames. Finish all "
    "requested fields and close the JSON. These are proposals requiring review."
)


SERIAL_TEXT_RETRY_PROMPT = (
    "The rejected output continued a numeric text sequence instead of checking the image. "
    "Reinspect only the supplied frames and crops; preserve every supplied frame in observations. "
    "Never extrapolate sequential numbers or enumerate hypothetical text. "
    "Race bib numbers are not logo identities. In readable_logo_text report at most 8 "
    "distinct, directly legible logo strings per frame. If there are more, record the "
    "omission in needs_review; if none is confidently legible, use [] and explain the "
    "uncertainty. Keep visible people and products and their differences in the other "
    "requested fields. Return a complete concise JSON object using the requested schema."
)
