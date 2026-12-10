from types import SimpleNamespace

import pytest

from wonderful_agent.kb.vector_store import PineconeKnowledgeBase


def test_generation_verification_checks_all_ids_and_sample_metadata():
    class Index:
        def list(self, namespace):
            assert namespace == "staged"
            yield SimpleNamespace(vectors=[SimpleNamespace(id="one"), SimpleNamespace(id="two")])

        def fetch(self, ids, namespace):
            assert ids == ["one"]
            return SimpleNamespace(vectors={"one": SimpleNamespace(metadata={
                "generation_id": "generation", "speciality_normalized": "cardiology",
                "location_normalized": "cluj",
            })})

    store = PineconeKnowledgeBase.__new__(PineconeKnowledgeBase)
    store._index = Index()
    store._namespace = "staged"
    samples = {"one": ("cardiology", "cluj")}
    store.verify({"one", "two"}, samples, "generation", timeout=0)
    with pytest.raises(TimeoutError):
        store.verify({"one", "missing"}, samples, "generation", timeout=0)
    with pytest.raises(TimeoutError):
        store.verify({"one", "two"}, samples, "wrong-generation", timeout=0)
