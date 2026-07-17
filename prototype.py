"""
from gpt4all import GPT4All
model = GPT4All("Meta-Llama-3-8B-Instruct.Q4_0.gguf") # downloads / loads a 4.66GB LLM
with model.chat_session():
    print(model.generate("How can I run LLMs efficiently on my laptop?", max_tokens=1024))

"""

from gpt4all import GPT4All
from sentence_transformers import SentenceTransformer
import faiss
import os
from gpt4all import GPT4All, Embed4All
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain_community.llms import gpt4all
from langchain_community.vectorstores import FAISS
import pickle  # Required for loading the processed_docs.pkl file
#from langchain.huggingface import HuggingFaceEmbeddings
from langchain.embeddings import HuggingFaceEmbeddings

# Local paths for models (Adjust as needed)
local_path = "/Applications/nomic.ai/GPT4All"
model_path = "/Applications/llama.cpp/models/ggml-vocab-falcon.gguf"
model_path = "/Users/jhansik/.cache/gpt4all"

def load_text_file(file_path, encoding='utf-8'):
    """
    Load the contents of a text file.
    Parameters:
    - file_path (str): The path to the text file.
    Returns:
    - str: The content of the text file.
    """
    try:
        with open(file_path, 'r', encoding=encoding) as file:
            content = file.read()
        return content
    except FileNotFoundError:
        print(f"Error: File not found at path '{file_path}'.")
        return None
    except Exception as e:
        print(f"Error: An unexpected error occurred - {e}")
        return None

def split_into_chunks(text, chunk_size=512):
    """
    Split the text into chunks of a specified size.
    Parameters:
    - text (str): The input text.
    - chunk_size (int): The size of each chunk. Default is 512.
    Returns:
    - list: A list of chunks.
    """
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    return '\n'.join(chunks)

def create_embeddings(text_chunks):
    """
    Create embeddings for a list of text chunks.
    Parameters:
    - text_chunks (list): A list of text chunks.
    Returns:
    - numpy.ndarray: An array of embeddings.
    """
    model = Embed4All()
    embeddings_vector = model.embed(text_chunks)
    print(f"\n\n\tTHIS IS THE LENGTH OF THE EMBEDDINGS VECTOR: {len(embeddings_vector)}\n\n")
    print(embeddings_vector)
    return embeddings_vector

def index_embeddings(embeddings):
    """
    Index embeddings using FAISS.
    Parameters:
    - embeddings (numpy.ndarray): An array of embeddings.
    Returns:
    - faiss.IndexFlatL2: A FAISS index.
    """
    embedding_array = np.array(embeddings).reshape(1, -1)
    index = faiss.IndexFlatL2(len(embedding_array[0]))
    index.add(embedding_array.astype('float32'))
    return index, embedding_array

def search_similar_chunks(query_vector, index, embeddings, k=10):
    """
    Search for similar chunks given a query embedding.
    Parameters:
    - query_embedding (numpy.ndarray): The query embedding.
    - index (faiss.IndexFlatL2): The FAISS index.
    - k (int): The number of similar chunks to retrieve. Default is 5.
    Returns:
    - list: Indices of similar chunks.
    """
    query_array = np.array(query_vector).reshape(1, -1).astype('float32')
    _, indices = index.search(query_array, k)
    similar_chunks = [embeddings[i] for i in indices.flatten()]
    print(f"Retrieved {k} similar chunks:")
    for idx in indices.flatten():
        chunk_metadata = embeddings[idx].metadata  # Assuming metadata is stored within the embeddings object
        print(f"Page: {chunk_metadata['page_number']}, Chunk Index: {chunk_metadata['chunk_index']}")

    return similar_chunks

if __name__ == "__main__":
    # Example usage:
    current_directory = os.getcwd()
    file_name = "/Users/jhansik/Documents/NS/code_testing1/Processed_Docs/Network-security-essentials-6th-edition-william-stallings"  # Replace 'example.txt' with the path to your text file
    file_path = os.path.join(current_directory, file_name)

    loaded_content = load_text_file(file_path)

    if loaded_content is not None:
        # Split the content into 512-character chunks
        chunks = split_into_chunks(loaded_content)
        # Create embeddings for the chunks
        embeddings = create_embeddings(chunks)  # Return the Query Vectors
        # Index the embeddings using FAISS
        index, Vector_arrays = index_embeddings(embeddings)
        
        # Example: Search for similar chunks given a query embedding
        Query_vector = Vector_arrays[0]
        # Search for similar chunks
        similar_chunks = search_similar_chunks(Query_vector, index, embeddings)

        print(similar_chunks)

    # ** New Code: Loading and Checking Metadata from processed_docs.pkl **

    # Load preprocessed documents
    with open("processed_docs.pkl", "rb") as f:
        docs_with_metadata = pickle.load(f)

    # Example: Print metadata to verify
    print("\nFirst 5 document chunks with metadata:")
    for doc in docs_with_metadata[:5]:  # Display first 5 chunks
        print(doc.metadata)
    
    # You can now proceed with using docs_with_metadata to create FAISS index or search
    # Optionally: Proceed to create FAISS index with these documents and metadata if required
    embedding_model = HuggingFaceEmbeddings(model_name="bert-base-uncased")
    vector_store = FAISS.from_documents(docs_with_metadata, embedding_model)
    vector_store.save_local("faiss_index_with_metadata")
    print("FAISS index with metadata saved.")


