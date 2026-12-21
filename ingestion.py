"""Script to load PDF files, split them into chunks, and save embeddings in ChromaDB."""

import os
import re
import sys

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import PDF_FILES, get_chroma_settings, get_embedding_model

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def clean_text(text):
    """Remove extra spaces and extra blank lines from extracted PDF text."""
    raw_lines = text.splitlines()
    cleaned_lines = []

    for line in raw_lines:
        single_spaced_line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(single_spaced_line)

    combined_text = "\n".join(cleaned_lines)
    combined_text = re.sub(r"\n{3,}", "\n\n", combined_text)
    return combined_text.strip()


def load_pdf_documents(pdf_paths=None):
    """Load both PDF files page by page and keep source filename and page number."""
    if pdf_paths is None:
        paths_to_load = PDF_FILES
    else:
        paths_to_load = pdf_paths

    all_pages = []

    for pdf_path in paths_to_load:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"Required PDF document not found: {pdf_path}. "
                "Ensure both dataset PDFs are placed in the data/ directory."
            )

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        filename = os.path.basename(pdf_path)

        for page_doc in pages:
            # PyPDFLoader starts page numbers at 0, so add 1 for human-readable numbers
            zero_based_page = page_doc.metadata.get("page", 0)
            human_page_number = int(zero_based_page) + 1

            page_doc.metadata["source"] = filename
            page_doc.metadata["page"] = human_page_number
            all_pages.append(page_doc)

    return all_pages


def preprocess_documents(documents):
    """Clean page text and skip empty pages while keeping source and page metadata."""
    cleaned_documents = []

    for doc in documents:
        cleaned_content = clean_text(doc.page_content)
        if cleaned_content == "":
            continue

        metadata = {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", 1),
        }
        cleaned_doc = Document(page_content=cleaned_content, metadata=metadata)
        cleaned_documents.append(cleaned_doc)

    return cleaned_documents


def chunk_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split cleaned pages into smaller overlapping chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


def store_embeddings(chunks):
    """Generate embeddings for all chunks and save them in ChromaDB without duplicates."""
    if len(chunks) == 0:
        raise ValueError("No document chunks available to store in ChromaDB.")

    persist_directory, collection_name = get_chroma_settings()
    os.makedirs(persist_directory, exist_ok=True)

    print("Generating embeddings...")
    embedding_model = get_embedding_model()

    print("Storing embeddings in ChromaDB...")
    client = chromadb.PersistentClient(path=persist_directory)

    # Delete existing collection so running this script again does not duplicate chunks
    existing_collections = client.list_collections()
    for collection in existing_collections:
        if collection.name == collection_name:
            client.delete_collection(name=collection_name)

    chunk_ids = []
    for index in range(len(chunks)):
        chunk = chunks[index]
        source = chunk.metadata.get("source", "doc")
        page = chunk.metadata.get("page", 0)
        chunk_id = f"{source}_p{page}_c{index}"
        chunk_ids.append(chunk_id)

    Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=collection_name,
        persist_directory=persist_directory,
        ids=chunk_ids,
    )


def run_ingestion():
    """Run all steps of the PDF ingestion pipeline."""
    print("Loading financial documents...")
    raw_pages = load_pdf_documents()
    print("Documents loaded successfully.")
    print(f"Total PDF pages: {len(raw_pages)}")

    cleaned_pages = preprocess_documents(raw_pages)
    chunks = chunk_documents(cleaned_pages)
    print(f"Total chunks created: {len(chunks)}")

    store_embeddings(chunks)
    print("Document ingestion completed successfully.")


if __name__ == "__main__":
    try:
        run_ingestion()
    except Exception as error:
        print(f"Ingestion failed: {error}", file=sys.stderr)
        sys.exit(1)
