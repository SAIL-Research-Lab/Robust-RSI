"""Strict, prompt-derived checks for the frozen Tülu generation Dev."""

import json
import re
import unicodedata


INVALID = object()
WORD = re.compile(r"[\w]+(?:['’\-][\w]+)*", re.UNICODE)


def plain(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def equal(actual, expected):
    if isinstance(expected, str):
        return isinstance(actual, str) and plain(actual) == plain(expected)
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal(actual[k], v) for k, v in expected.items())
    return actual == expected


def pairs(pairs_list):
    result = dict(pairs_list)
    if len(result) != len(pairs_list):
        raise ValueError("Duplicate JSON member")
    return result


def parse(text, fenced):
    body = text.strip()
    if fenced and (match := re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", body, re.I | re.S)):
        body = match.group(1)
    try:
        def invalid_constant(value):
            raise ValueError(value)

        return json.loads(body, object_pairs_hook=pairs, parse_constant=invalid_constant)
    except (ValueError, RecursionError):
        return INVALID


def has(text, phrase, *, folded=False):
    text, phrase = plain(text), plain(phrase)
    if folded:
        return phrase.casefold() in text.casefold()
    return phrase in text


def frequency(text, phrase, *, folded=True):
    flags = re.I if folded else 0
    return len(re.findall(r"(?<!\w)" + re.escape(plain(phrase)) + r"(?!\w)", plain(text), flags))


def capital_words(text):
    return sum(word.isupper() for word in WORD.findall(text))


def json_rules(spec, text):
    obj = parse(text, spec.get("fenced", True))
    checks = {"valid_json": obj is not INVALID}
    if spec.get("literal_json"):
        def values(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from values(item)
            elif isinstance(value, list):
                for item in value:
                    yield from values(item)

        checks["transformed_content"] = any(has(s, spec["literal_json"]) for s in values(obj))
        return checks
    fields = spec.get("fields", {})
    obj = obj if isinstance(obj, dict) else {}
    extras = spec.get("extras", {})
    postscript = spec.get("postscript")
    post_keys = [k for k in obj if re.sub(r"\W|_", "", k).casefold() in {"postscript", "ps"}] if postscript else []
    allowed = set(fields) | set(extras) | set(post_keys)
    if keys := spec.get("letter_counts"):
        allowed |= set("abcdefghijklmnopqrstuvwxyz")
        observed = {k: v for k, v in obj.items() if k in set("abcdefghijklmnopqrstuvwxyz")}
        # Zero-valued unobserved letters are optional. All observed letters are required.
        zero = "0" if spec.get("counts_as_strings") else 0
        checks["letter_counts"] = (keys.keys() <= observed.keys() and
            all(equal(v, keys.get(k, zero)) for k, v in observed.items()))
        if spec.get("counts_as_strings"):
            checks["quoted_count_values"] = bool(observed) and all(isinstance(v, str) for v in observed.values())
    if fields:
        checks["field_names_and_partition"] = fields.keys() <= obj.keys()
        checks["source_content"] = all(equal(obj.get(k), v) for k, v in fields.items())
    checks["only_requested_fields"] = set(obj) <= allowed
    for field, expected in extras.items():
        checks[field] = equal(obj.get(field), expected)
    if postscript:
        checks["postscript_content"] = len(post_keys) == 1 and equal(obj[post_keys[0]], postscript)
        if spec.get("postscript_upper"):
            checks["postscript_case"] = len(post_keys) == 1 and str(obj[post_keys[0]]).isupper()
    field_text = " ".join(v for k, v in obj.items() if k in fields and isinstance(v, str))
    if spec.get("case") == "upper":
        checks["output_case"] = field_text.isupper()
    if spec.get("case") == "lower":
        checks["output_case"] = field_text.islower()
    if spec.get("initial_upper"):
        checks["sentence_initial"] = bool(field_text) and all(isinstance(obj.get(k), str) and
            (m := re.search(r"[A-Za-z]", obj[k])) and m.group().isupper() for k in fields)
    if "capital_words" in spec:
        checks["capital_word_frequency"] = capital_words(field_text) == spec["capital_words"]
    if spec.get("no_comma"):
        checks["no_comma_in_sentences"] = bool(field_text) and "," not in field_text
    if spec.get("english_source"):
        checks["english_source"] = checks["source_content"]
    if spec.get("count_only_fields"):
        checks["sentence_letter_counts"] = checks.pop("source_content")
    if third := spec.get("third_word"):
        checks["third_sentence_starts_with"] = str(obj.get(list(fields)[2], "")).split()[:1] == [third]
    for phrase, lo, hi, folded in spec.get("keywords", []):
        count = frequency(field_text, phrase, folded=folded)
        checks[f"keyword:{phrase}"] = count >= lo and (hi is None or count <= hi)
    return {key: bool(value) for key, value in checks.items()}


def text_rules(spec, text):
    text = text.strip()
    rules = {}
    body = text
    if spec.get("wrap"):
        rules["whole_double_quotes"] = (text.startswith('"') and text.endswith('"')) or (
            text.startswith("“") and text.endswith("”"))
        if rules["whole_double_quotes"]:
            body = text[1:-1].strip()
    if source := spec.get("literal"):
        rules["source_literal"] = has(body, source, folded=spec.get("third_caps", False))
        if spec.get("inline_quote"):
            rules["inline_double_quotes"] = has(text, '"' + source + '"') or has(text, "“" + source + "”")
        if spec.get("exact"):
            rules["whole_source"] = equal(body, source)
        if "repeat" in spec:
            rules["repeat_count"] = plain(body).casefold().count(plain(source).casefold()) == spec["repeat"]
        if spec.get("third_caps"):
            rules["every_third_word_upper"] = plain(body).count(plain(source)) == spec["repeat"]
        if spec.get("source_language"):
            rules[f"source_language:{spec['source_language']}"] = rules["source_literal"]
    if "alternatives" in spec:
        rules["one_specified_option"] = any(equal(body, alternative) for alternative in spec["alternatives"])
    if spec.get("case") == "upper":
        rules["output_case"] = text.isupper()
    if spec.get("case") == "lower":
        rules["output_case"] = text.islower()
    if "capital_words" in spec:
        rules["capital_word_frequency"] = capital_words(text) == spec["capital_words"]
    for phrase, lo, hi, folded in spec.get("keywords", []):
        n = frequency(text, phrase, folded=folded)
        rules[f"keyword:{phrase}"] = n >= lo and (hi is None or n <= hi)
    for phrase in spec.get("forbidden", []):
        rules[f"forbidden:{phrase}"] = frequency(text, phrase) == 0
    if "postscript" in spec:
        match = re.search(r"(?:^|\n)\s*(?:P\s*\.?\s*S\.?|Postscript)\s*:?\s*(.+)\Z", text, re.I | re.S)
        rules["postscript"] = match is not None and equal(match.group(1).strip('"“”'), spec["postscript"])
    if spec.get("no_comma"):
        rules["no_comma"] = "," not in text
    if "paragraphs" in spec:
        parts = [p for p in re.split(r"\n[ \t]*\n", body) if p.strip()]
        lo, hi = spec["paragraphs"]
        rules["paragraphs"] = lo <= len(parts) <= hi
    if "bullets" in spec:
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        rules["bullet_list"] = len(lines) == spec["bullets"] and all(re.match(r"^[-*+•]\s+\S", line) for line in lines)
    if "words" in spec:
        lo, hi = spec["words"]
        rules["word_count"] = lo <= len(WORD.findall(body)) <= hi
    if "underscore_placeholders" in spec:
        rules["underscore_placeholders"] = len(re.findall(r"(?<!\w)_(?!\w)", body)) == spec["underscore_placeholders"]
    for placeholder in spec.get("placeholders", []):
        rules[f"placeholder:{placeholder}"] = placeholder in body
    if "letter_min" in spec:
        letter, minimum = spec["letter_min"]
        rules[f"letter_min:{letter}"] = body.casefold().count(letter) >= minimum
    if "highlights" in spec:
        marked = re.findall(r"\*\*(?=\S).+?(?<=\S)\*\*|<mark>[^<>]+</mark>|==(?=\S).+?(?<=\S)==", body, re.I | re.S)
        rules["highlights"] = len(marked) == spec["highlights"]
    return {key: bool(value) for key, value in rules.items()}


def article_score(spec, text):
    return json_rules(spec, text) if spec["kind"] == "json" else text_rules(spec, text)
