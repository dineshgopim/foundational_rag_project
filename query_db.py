from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS # IMPORT FAISS

user_question = "What is the supreme art of war?"

embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

print("Loading FAISS vector store from disk...")
# Load the local FAISS index
vector_store = FAISS.load_local(
    "faiss_index", 
    embeddings=embedding_function,
    allow_dangerous_deserialization=True # Add this flag
)
print("FAISS vector store loaded successfully.")


retriever = vector_store.as_retriever(search_kwargs={'k': 3})

print(f"\nSearching for chunks relevant to: '{user_question}'")
results = retriever.invoke(user_question)

print(f"\n--- Top {len(results)} Relevant Chunks Found ---")
if results:
    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(f"Content: {doc.page_content}")
        print(f"Source: {doc.metadata.get('source', 'N/A')}")
else:
    print("No relevant documents were found.")