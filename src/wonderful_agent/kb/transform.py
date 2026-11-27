import hashlib

from ..schema import DoctorRecord


def build_point_id(record: DoctorRecord) -> str:
    """Stable id derived from the doctor's email, so re-upserting the same
    doctor on every full-resync run overwrites rather than duplicates."""
    return hashlib.sha256(record.email.lower().encode("utf-8")).hexdigest()


def build_embedding_text(record: DoctorRecord) -> str:
    languages = ", ".join(record.languages) if record.languages else "unspecified"
    return (
        f"Dr. {record.first_name} {record.last_name} is a {record.speciality} "
        f"specialist at {record.clinic_name} in {record.location}, {record.county} "
        f"county. Address: {record.address}, {record.postal_code}. "
        f"{record.years_experience} years of experience, educated at {record.education}. "
        f"Speaks {languages}. Available {record.availability}. Patient rating: {record.rating}/5."
    )


def build_metadata(record: DoctorRecord, embedding_text: str) -> dict:
    """Carries every field verbatim (plus the embedding text) so retrieval can
    answer with exact ground-truth values instead of ones reconstructed from a
    paraphrased embedding."""
    metadata = record.model_dump(mode="json")
    metadata["text"] = embedding_text
    return metadata
