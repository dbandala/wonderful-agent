from types import SimpleNamespace

import pytest

from wonderful_agent.retrieval.search import DoctorSearch, build_metadata_filter

SAMPLE_METADATA = {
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
    "text": "Dr. Ionut Dumitrescu is a Psychiatry specialist ...",
}


def test_build_metadata_filter_with_no_args_returns_none():
    assert build_metadata_filter() is None


def test_build_metadata_filter_builds_eq_clauses():
    filter_ = build_metadata_filter(speciality="Cardiology", location="Cluj-Napoca", county="Cluj")
    assert filter_ == {
        "speciality_normalized": {"$eq": "cardiology"},
        "location_normalized": {"$eq": "cluj-napoca"},
        "county_normalized": {"$eq": "cluj"},
    }


def test_build_metadata_filter_language_uses_in_clause():
    filter_ = build_metadata_filter(language="Italian")
    assert filter_ == {"languages_normalized": {"$in": ["italian"]}}


def test_filters_normalize_case_unicode_and_aliases():
    assert build_metadata_filter(speciality=" Cardiologist ", location="ＣＬＵＪ-Napoca") == {
        "speciality_normalized": {"$eq": "cardiology"},
        "location_normalized": {"$eq": "cluj-napoca"},
    }
    with pytest.raises(ValueError):
        build_metadata_filter(speciality="  ")


class FakeEmbedder:
    def __init__(self):
        self.dimension = 3
        self.received_texts: list[str] = []

    def embed_batch(self, texts):
        self.received_texts.append(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeIndex:
    def __init__(self, matches):
        self._matches = matches
        self.last_query_kwargs: dict | None = None

    def query(self, **kwargs):
        self.last_query_kwargs = kwargs
        return SimpleNamespace(matches=self._matches)


def _make_search(matches, settings_overrides=None):
    from wonderful_agent.config import Settings

    settings = Settings(
        pinecone_api_key="test-key",
        openai_api_key="test-key",
        pinecone_namespace="doctors",
        **(settings_overrides or {}),
    )
    embedder = FakeEmbedder()
    search = DoctorSearch.__new__(DoctorSearch)
    search._settings = settings
    search._namespace = settings.pinecone_namespace
    search._embedder = embedder
    search._index = FakeIndex(matches)
    return search, embedder


def test_search_embeds_query_and_maps_metadata_to_results():
    match = SimpleNamespace(metadata=SAMPLE_METADATA, score=0.87)
    search, embedder = _make_search([match])

    results = search.search("chest pain", speciality="Psychiatry", top_k=3)

    assert embedder.received_texts == [["chest pain"]]
    assert len(results) == 1
    result = results[0]
    assert result.score == 0.87
    assert result.first_name == "Ionut"
    assert result.phone == "+40-279-189-704"
    assert result.languages == ["Italian"]


def test_search_passes_filter_and_namespace_to_index_query():
    search, _ = _make_search([])

    search.search("chest pain", speciality="Cardiology", top_k=7)

    kwargs = search._index.last_query_kwargs
    assert kwargs["top_k"] == 7
    assert kwargs["namespace"] == "doctors"
    assert kwargs["filter"] == {"speciality_normalized": {"$eq": "cardiology"}}
    assert kwargs["include_metadata"] is True


def test_search_returns_empty_list_when_no_matches():
    search, _ = _make_search([])
    assert search.search("anything") == []


def test_search_rejects_missing_result_metadata():
    search, _ = _make_search([SimpleNamespace(metadata=None, score=0.9)])
    with pytest.raises(ValueError, match="missing metadata"):
        search.search("anything")
