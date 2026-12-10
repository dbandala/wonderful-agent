import json
from uuid import uuid4

import pytest

from wonderful_agent.kb.directory import DirectorySnapshot, build_snapshot
from wonderful_agent.kb.generation import Generation, generation_dir, load_active, publish
from wonderful_agent.kb.migrate_ids import migrate
from wonderful_agent.config import Settings
from wonderful_agent.schema import SourceDoctorRecord


def record(location, speciality="Cardiology"):
    return SourceDoctorRecord(
        record_id=uuid4(), first_name="Ana", last_name="Example", clinic_name="Clinic",
        location=location, speciality=speciality, address="Street", phone="123",
        email="a@example.com", postal_code="123", county="County", years_experience=1,
        education="School", languages=["English"], availability="Monday", rating=4,
    )


def test_distinct_cities_are_complete_and_paginated(tmp_path):
    generation = uuid4()
    records = [record(f"City {n:03}") for n in range(150)]
    records.extend([record("CITY 001"), record("Other", "Pediatrics")])
    path = tmp_path / "snapshot.sqlite"
    build_snapshot(path, generation, records)
    directory = DirectorySnapshot(path, generation, len(records))
    first = directory.cities("CARDIOLOGIST")
    second = directory.cities("cardiology", first.next_after)
    assert len(first.cities) == 100
    assert len(second.cities) == 50
    assert second.next_after is None
    assert len({city.casefold() for city in first.cities + second.cities}) == 150
    assert directory.cities("no such speciality").cities == []
    with pytest.raises(ValueError):
        directory.cities("cardiology", "INVALID")


def test_generation_promotion_is_atomic_and_rejects_mismatch(tmp_path):
    generation = uuid4()
    directory = generation_dir(tmp_path, generation)
    directory.mkdir()
    build_snapshot(directory / "directory.sqlite", generation, [record("Cluj")])
    info = Generation(id=generation, index_name="test", namespace=f"test-{generation}",
                      embedding_model="model", record_count=1)
    (directory / "generation.json").write_text(info.model_dump_json())
    publish(tmp_path, generation)
    active, snapshot = load_active(tmp_path, "test", "model", "test")
    assert active.id == generation
    assert snapshot.cities("cardiology").cities == ["Cluj"]
    with pytest.raises(ValueError):
        load_active(tmp_path, "other-index", "model", "test")
    broken = uuid4()
    with pytest.raises(FileNotFoundError):
        publish(tmp_path, broken)
    assert load_active(tmp_path, "test", "model", "test")[0].id == generation


def test_migration_preserves_original_and_never_overwrites(tmp_path):
    source = tmp_path / "source.json"
    destination = tmp_path / "migrated.json"
    value = record("Cluj").model_dump(mode="json", exclude={"record_id"})
    source.write_text(json.dumps([value, value]))
    original = source.read_bytes()
    assert migrate(source, destination) == 2
    migrated = json.loads(destination.read_text())
    assert migrated[0]["record_id"] != migrated[1]["record_id"]
    assert source.read_bytes() == original
    with pytest.raises(FileExistsError):
        migrate(source, destination)
    with pytest.raises(ValueError):
        migrate(destination, tmp_path / "again.json")


def test_migrated_example_preserves_all_rows_and_city_counts(tmp_path):
    from wonderful_agent.kb.datasource import JSONFileDataSource
    from wonderful_agent.kb.pipeline import validate_source

    original = list(JSONFileDataSource("data/healthcare_data.json").fetch_records())
    records = validate_source(JSONFileDataSource("data/healthcare_data_v2.json"))
    assert len(records) == len(original) == 7029
    assert all(record.model_dump(mode="json", exclude={"record_id"}) == raw
               for record, raw in zip(records, original))
    generation = uuid4()
    path = tmp_path / "example.sqlite"
    build_snapshot(path, generation, records)
    directory = DirectorySnapshot(path, generation, len(records))
    cities = directory.cities("cardiologists")
    assert len(cities.cities) == 42
    assert cities.next_after is None
    assert sum(r.speciality == "Cardiology" for r in records) == 362
    assert sum(r.speciality == "Cardiology" and r.location == "Cluj-Napoca" for r in records) == 8


def test_staging_is_isolated_and_failed_promotion_keeps_active(tmp_path, monkeypatch):
    from wonderful_agent.kb import cli

    source = tmp_path / "source.json"
    source.write_text(json.dumps([record("Cluj").model_dump(mode="json")]))
    settings = Settings(
        _env_file=None, data_source_path=str(source), generation_root=str(tmp_path / "generations"),
        pinecone_api_key="test", openai_api_key="test", pinecone_index_name="test-index",
        pinecone_namespace="test-prefix", openai_embedding_model="test-model",
    )
    stores = []

    class Store:
        def __init__(self, namespace):
            self.namespace = namespace
            self.ids = set()
            self.fail = False

        def ensure_index(self, dimension):
            assert dimension == 2

        def upsert_batch(self, ids, vectors, metadatas):
            self.ids.update(ids)
            assert metadatas[0]["location_normalized"] == "cluj"

        def attach_index(self):
            pass

        def verify(self, ids, samples, generation):
            if self.fail:
                raise TimeoutError("staging incomplete")
            assert ids
            assert samples

    def store_for(_settings, namespace):
        matching = next((store for store in stores if store.namespace == namespace), None)
        if matching is not None:
            return matching
        store = Store(namespace)
        stores.append(store)
        return store

    class Embedder:
        dimension = 2

        def __init__(self, **kwargs):
            pass

        def embed_batch(self, texts):
            return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(cli, "store_for", store_for)
    monkeypatch.setattr(cli, "OpenAIEmbedder", Embedder)
    first = cli.stage(settings)
    assert stores[0].namespace == f"test-prefix-{first}"
    assert len(stores[0].ids) == 1
    cli.promote(settings, first)
    second = cli.stage(settings)
    stores[1].fail = True
    with pytest.raises(TimeoutError):
        cli.promote(settings, second)
    active, _ = load_active(tmp_path / "generations", "test-index", "test-model", "test-prefix")
    assert active.id == first
