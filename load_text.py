from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS # IMPORT FAISS

file_path = "the_art_of_war.txt"
loader = TextLoader(file_path, encoding='utf-8',autodetect_encoding=True)
documents = loader.load()
print(f"Loaded document with {len(documents[0].page_content)} characters.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=100
    )

chunks = text_splitter.split_documents(documents)
print(f"Split the document into {len(chunks)} chunks.")

embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

print("Creating FAISS vector store and embeddings...")

vector_store = FAISS.from_documents(chunks, embedding_function)     # Create the vector store using FAISS

# Save the vector store locally
vector_store.save_local("faiss_index") # We'll save it to a new folder

print("FAISS vector store created and saved to 'faiss_index' directory.")