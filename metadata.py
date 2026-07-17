from langchain_community.document_loaders import PyPDFLoader
import pickle 
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load the PDF document
loader = PyPDFLoader("/Users/jhansik/Documents/NS/code_testing1/Docs/Network-security-essentials-6th-edition-william-stallings.pdf")
documents = loader.load()

# Add metadata with page numbers
for i, doc in enumerate(documents):
    doc.metadata["page"] = i + 1  # Assuming each doc corresponds to a page

# Split into chunks with metadata
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs_with_metadata = text_splitter.split_documents(documents)

with open("processed_docs.pkl", "wb") as f:
    pickle.dump(docs_with_metadata, f)

print("Document processing complete. Data saved as processed_docs.pkl")
