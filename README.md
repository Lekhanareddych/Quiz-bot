Quiz-Bot

A locally-run network security quiz bot built with a Retrieval-Augmented Generation (RAG) pipeline. It runs entirely offline so no course material or user data leaves your machine.

What it does

Extracts and chunks text from network security PDFs (textbooks, lecture slides)
Generates embeddings for those chunks and indexes them with FAISS
Retrieves relevant chunks for a given query
Uses a local LLM (via GPT4All) to generate quiz questions and answers from retrieved content


Tech Stack

LLM: GPT4All (Meta-Llama-3-8B-Instruct, GGUF format)
Embeddings: HuggingFace BERT / Embed4All
Vector DB: FAISS
PDF parsing: PyMuPDF (fitz), LangChain's PyPDFLoader
Text splitting: LangChain RecursiveCharacterTextSplitter
Language: Python

Project Structure

|        File          |   Purpose |
| `faiseindeximple.py` | Extracts text from PDFs, chunks it, generates BERT embeddings, builds a FAISS index, saves chunk metadata to JSON |
| `metadata.py`        | Loads a PDF with LangChain, splits it into chunks with page-level metadata, pickles the result |
| `merge_text.py`      | Merges multiple `.txt` files from a folder into a single combined document |
| `prototype.py`       | Main pipeline prototype: loads text, chunks it, creates embeddings, builds/searches a FAISS index, and demonstrates retrieval with metadata |
| `guidegpt.py`        | Minimal example of loading and querying the local GPT4All LLM |


Setup

1. Clone the repo:
```bash
git clone https://github.com/YOUR-USERNAME/Quiz-bot.git
cd Quiz-bot
```

2. Install dependencies:
```bash
pip install gpt4all sentence-transformers faiss-cpu transformers torch pymupdf langchain langchain-community numpy
```

3. Download the LLM model (GPT4All will auto-download on first run, ~4.66GB):
```python
from gpt4all import GPT4All
model = GPT4All("Meta-Llama-3-8B-Instruct.Q4_0.gguf")
```

4. Place your source PDFs in a `Docs/` folder in the project root.

Usage

Build the FAISS index from your PDFs:
```bash
python faiseindeximple.py
```

Run the prototype retrieval/generation pipeline:
```bash
python prototype.py
```


Known Limitations

File paths in metadata.py, merge_text.py, and prototype.py are hardcoded to a local machine and need to be updated before running elsewhere.
No unified entry point yet — the scripts are separate pipeline stages, not a single connected application.

Data Privacy

All processing (PDF parsing, embedding, retrieval, generation) runs locally. No data is sent to external servers.