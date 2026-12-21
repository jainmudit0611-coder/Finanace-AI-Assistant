"""Functions to load ChromaDB and search for relevant document chunks."""

import os

import chromadb
from langchain_chroma import Chroma

from config import get_chroma_settings, get_embedding_model

DEFAULT_TOP_K = 4


def get_vector_store():
    """Open the saved ChromaDB collection after checking that it exists and has data."""
    persist_directory, collection_name = get_chroma_settings()

    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            "Vector database directory is missing. "
            "Please run 'python ingestion.py' before querying the assistant."
        )

    client = chromadb.PersistentClient(path=persist_directory)
    existing_collections = client.list_collections()

    collection_found = False
    for collection in existing_collections:
        if collection.name == collection_name:
            collection_found = True
            break

    if not collection_found:
        raise FileNotFoundError(
            f"Vector database collection '{collection_name}' was not found. "
            "Please run 'python ingestion.py' before querying the assistant."
        )

    collection = client.get_collection(name=collection_name)
    if collection.count() == 0:
        raise ValueError(
            f"Vector database collection '{collection_name}' is empty. "
            "Please run 'python ingestion.py' to populate the knowledge base."
        )

    embedding_model = get_embedding_model()
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=persist_directory,
        create_collection_if_not_exists=False,
    )
    return vector_store


def retrieve_documents(question, k=DEFAULT_TOP_K):
    """Search ChromaDB using semantic similarity and return the top-k chunks."""
    if not question or question.strip() == "":
        return []

    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    documents = retriever.invoke(question.strip())
    return documents
