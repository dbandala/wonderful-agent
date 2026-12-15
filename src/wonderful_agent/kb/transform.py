from uuid import UUID

from ..normalization import normalize_filter
from ..schema import DoctorRecord, SourceDoctorRecord


def build_point_id(record: SourceDoctorRecord) -> str:
    return str(record.record_id)


def build_embedding_text(record: DoctorRecord) -> str:
    languages = ", ".join(record.languages) if record.languages else "unspecified"
    return (
        f"Dr. {record.first_name} {record.last_name} is a {record.speciality} "
        f"specialist at {record.clinic_name} in {record.location}, {record.county} "
        f"county. Address: {record.address}, {record.postal_code}. "
        f"{record.years_experience} years of experience, educated at {record.education}. "
        f"Speaks {languages}. Available {record.availability}. Patient rating: {record.rating}/5."
    )


def build_metadata(record: SourceDoctorRecord, embedding_text: str, generation: UUID) -> dict:
    """Carries every field verbatim (plus the embedding text) so retrieval can
    answer with exact ground-truth values instead of ones reconstructed from a
    paraphrased embedding."""
    metadata = record.model_dump(mode="json")
    metadata["text"] = embedding_text
    metadata["generation_id"] = str(generation)
    metadata["speciality_normalized"] = normalize_filter(record.speciality, speciality=True)
    metadata["location_normalized"] = normalize_filter(record.location)
    metadata["county_normalized"] = normalize_filter(record.county)
    metadata["languages_normalized"] = [normalize_filter(language) for language in record.languages]
    return metadata
