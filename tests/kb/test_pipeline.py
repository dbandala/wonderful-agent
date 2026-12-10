import pytest
from uuid import uuid4

from wonderful_agent.kb.pipeline import run_generation_path

VALID_RECORD = {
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

INVALID_RECORD = {**VALID_RECORD, "email": "not-an-email", "rating": 9.9}


class FakeDataSource:
    def __init__(self, records):
        self._records = records

    def fetch_records(self):
        return self._records


class FakeEmbedder:
    def __init__(self):
        self.dimension = 3
        self.calls: list[list[str]] = []

    def embed_batch(self, texts):
        self.calls.append(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeVectorStore:
    def __init__(self):
        self.ensured_dimension = None
        self.upserted = None
        self.reconciled_with = None

    def ensure_index(self, dimension):
        self.ensured_dimension = dimension

    def upsert_batch(self, ids, vectors, metadatas):
        self.upserted = (ids, vectors, metadatas)

    def reconcile_deletions(self, current_ids):
        self.reconciled_with = current_ids
        return 0


def test_run_generation_path_happy_case(tmp_path):
    second = {**VALID_RECORD, "record_id": str(uuid4())}
    datasource = FakeDataSource([VALID_RECORD, second])
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore()

    result = run_generation_path(datasource, embedder, vector_store, tmp_path / "snapshot.sqlite", uuid4())

    assert result.fetched == 2
    assert result.valid == 2
    assert result.upserted == 2
    assert vector_store.ensured_dimension == 3
    assert len(vector_store.upserted[0]) == 2  # ids
    assert vector_store.reconciled_with is None


def test_run_generation_path_rejects_invalid_records_before_writes(tmp_path):
    datasource = FakeDataSource([VALID_RECORD, INVALID_RECORD])
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore()

    with pytest.raises(ValueError, match="Invalid source record"):
        run_generation_path(datasource, embedder, vector_store, tmp_path / "snapshot.sqlite", uuid4())
    assert vector_store.upserted is None
    assert embedder.calls == []


@pytest.mark.parametrize("records", [[], [VALID_RECORD, VALID_RECORD], [{k: v for k, v in VALID_RECORD.items() if k != "record_id"}]])
def test_run_generation_path_rejects_empty_or_bad_ids(tmp_path, records):
    datasource = FakeDataSource(records)
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore()

    with pytest.raises(ValueError):
        run_generation_path(datasource, embedder, vector_store, tmp_path / "snapshot.sqlite", uuid4())

    assert vector_store.upserted is None
    assert vector_store.reconciled_with is None
