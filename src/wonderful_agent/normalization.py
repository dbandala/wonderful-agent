import unicodedata


SPECIALITY_ALIASES = {
    "cardiologist": "cardiology",
    "cardiologists": "cardiology",
}


def normalize_filter(value: str, *, speciality: bool = False) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if not normalized:
        raise ValueError("Filter values must not be blank.")
    if speciality:
        return SPECIALITY_ALIASES.get(normalized, normalized)
    return normalized
