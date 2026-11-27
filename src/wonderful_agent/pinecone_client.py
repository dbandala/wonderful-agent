from pinecone import Index, Pinecone


def build_client(api_key: str) -> Pinecone:
    return Pinecone(api_key=api_key)


def get_index(client: Pinecone, index_name: str) -> Index:
    return client.Index(index_name)
