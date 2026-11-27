from wonderful_agent.kb.transform import build_embedding_text, build_metadata, build_point_id
from wonderful_agent.schema import DoctorRecord

SAMPLE = {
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
    record = DoctorRecord.model_validate(SAMPLE)
    assert build_point_id(record) == build_point_id(record)


def test_build_point_id_differs_by_email():
    record_a = DoctorRecord.model_validate(SAMPLE)
    record_b = DoctorRecord.model_validate({**SAMPLE, "email": "someone.else@example.ro"})
    assert build_point_id(record_a) != build_point_id(record_b)


def test_build_point_id_is_case_insensitive_on_email():
    record_a = DoctorRecord.model_validate(SAMPLE)
    record_b = DoctorRecord.model_validate({**SAMPLE, "email": SAMPLE["email"].upper()})
    assert build_point_id(record_a) == build_point_id(record_b)


def test_build_embedding_text_mentions_key_fields():
    record = DoctorRecord.model_validate(SAMPLE)
    text = build_embedding_text(record)
    for expected in ("Ionut", "Dumitrescu", "Psychiatry", "Clinica Cluj-Napoca Care", "Cluj-Napoca", "Italian"):
        assert expected in text


def test_build_metadata_carries_every_field_and_text():
    record = DoctorRecord.model_validate(SAMPLE)
    text = build_embedding_text(record)
    metadata = build_metadata(record, text)
    assert metadata["text"] == text
    assert metadata["email"] == SAMPLE["email"]
    assert metadata["speciality"] == "Psychiatry"
    assert metadata["languages"] == ["Italian"]
