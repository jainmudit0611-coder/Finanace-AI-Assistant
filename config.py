"""Configuration and OpenAI model setup."""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Project folder and file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ENV_FILE = os.path.join(BASE_DIR, ".env")

PDF_FILES = [
    os.path.join(DATA_DIR, "bcfp_your-money-goals_debt_booklet_print.pdf"),
    os.path.join(DATA_DIR, "cfpb_ymyg_want-credit-to-work-for-you_booklet_print.pdf"),
]

DEFAULT_CHROMA_DIR = "./vector_store"
DEFAULT_COLLECTION_NAME = "financial_documents"


def load_environment():
    """Load environment variables from the .env file."""
    load_dotenv(dotenv_path=ENV_FILE, override=True)


def validate_env_vars(required_vars=None):
    """Check that all required OpenAI environment variables are set."""
    load_environment()

    if required_vars is None:
        required_vars = [
            "OPENAI_API_KEY",
            "OPENAI_CHAT_MODEL",
            "OPENAI_EMBEDDING_MODEL",
        ]

    env_values = {}
    missing_vars = []

    for var_name in required_vars:
        value = os.getenv(var_name, "").strip()
        if value == "":
            missing_vars.append(var_name)
        else:
            env_values[var_name] = value

    if len(missing_vars) > 0:
        missing_text = ", ".join(missing_vars)
        raise ValueError(
            f"Missing required OpenAI configuration: {missing_text}. "
            "Please copy .env.example to .env and provide valid OpenAI API credentials."
        )

    return env_values


def get_chroma_settings():
    """Get the ChromaDB storage folder path and collection name."""
    load_environment()

    persist_dir = os.getenv("CHROMA_PERSIST_DIRECTORY", DEFAULT_CHROMA_DIR).strip()
    if persist_dir == "":
        persist_dir = DEFAULT_CHROMA_DIR

    # Convert relative folder path to an absolute path inside the project folder
    if not os.path.isabs(persist_dir):
        persist_dir = os.path.abspath(os.path.join(BASE_DIR, persist_dir))

    collection_name = os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME).strip()
    if collection_name == "":
        collection_name = DEFAULT_COLLECTION_NAME

    return persist_dir, collection_name


def get_chat_model(temperature=0.0):
    """Create and return the OpenAI chat model."""
    env = validate_env_vars(["OPENAI_API_KEY", "OPENAI_CHAT_MODEL"])
    chat_model = ChatOpenAI(
        model=env["OPENAI_CHAT_MODEL"],
        api_key=env["OPENAI_API_KEY"],
        temperature=temperature,
    )
    return chat_model


def get_embedding_model():
    """Create and return the OpenAI embedding model."""
    env = validate_env_vars(["OPENAI_API_KEY", "OPENAI_EMBEDDING_MODEL"])
    embedding_model = OpenAIEmbeddings(
        model=env["OPENAI_EMBEDDING_MODEL"],
        api_key=env["OPENAI_API_KEY"],
    )
    return embedding_model
