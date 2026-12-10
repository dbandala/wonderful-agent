from wonderful_agent.kb.transform import build_embedding_text, build_metadata, build_point_id
from wonderful_agent.schema import SourceDoctorRecord
from uuid import uuid4

SAMPLE = {
    "record_id": "d27f1485-bbad-4905-91ed-d68bb17a6259",
    "first_name": "Ionut",
    "last_name": "Dumitrescu",
    "clinic_name": "Clinica Cluj-Napoca Care",
    "location": "Cluj-Napoca",
    "speciality": "Psychiatry",
    "address": "Strada Victoriei 29",
    "phone": "+40-279-189-704",
    "email": "ionut.dumitrescu@clinica-cluj-napoca-care.ro",
    "postal_code": "542417",
    "county": "Cluj",
    "years_experience": 3,
    "education": "Carol Davila University of Medicine and Pharmacy",
    "languages": ["Italian"],
    "availability": "Mon-Fri 08:00-16:00",
    "rating": 3.2,
}


def test_build_point_id_is_deterministic():
    record = SourceDoctorRecord.model_validate(SAMPLE)
    assert build_point_id(record) == build_point_id(record)


def test_build_point_id_distinguishes_shared_email():
    record_a = SourceDoctorRecord.model_validate(SAMPLE)
    record_b = SourceDoctorRecord.model_validate({**SAMPLE, "record_id": "a9b35556-cc76-4f69-892f-1055898c4a8d"})
    assert build_point_id(record_a) != build_point_id(record_b)


def test_build_point_id_does_not_change_with_record_edits():
    record_a = SourceDoctorRecord.model_validate(SAMPLE)
    record_b = SourceDoctorRecord.model_validate({**SAMPLE, "email": "new@example.com", "location": "New city"})
    assert build_point_id(record_a) == build_point_id(record_b)


def test_build_embedding_text_mentions_key_fields():
    record = SourceDoctorRecord.model_validate(SAMPLE)
    text = build_embedding_text(record)
    for expected in ("Ionut", "Dumitrescu", "Psychiatry", "Clinica Cluj-Napoca Care", "Cluj-Napoca", "Italian"):
        assert expected in text


def test_build_metadata_carries_every_field_and_text():
    record = SourceDoctorRecord.model_validate(SAMPLE)
    text = build_embedding_text(record)
    metadata = build_metadata(record, text, uuid4())
    assert metadata["text"] == text
    assert metadata["email"] == SAMPLE["email"]
    assert metadata["speciality"] == "Psychiatry"
    assert metadata["languages"] == ["Italian"]
    assert metadata["speciality_normalized"] == "psychiatry"
    assert metadata["languages_normalized"] == ["italian"]
