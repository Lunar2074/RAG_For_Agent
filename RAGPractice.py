import pymupdf

# Part 1
pdf_file = "W2.pdf"
doc = pymupdf.open(pdf_file)

out = open("output.txt", "wb")

#Part 2 - Extract text and save to output.txt
for page in doc:
    text = page.get_text().encode("utf8")
    out.write(text)
    out.write(bytes((12,)))
out.close()

from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100, length_function=len)

all_text = "\n".join(page.get_text() for page in doc)
chunks = text_splitter.split_text(all_text) # This is our chunks list
print(chunks[0])

# Part 3 - Create embeddings
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="./all-MiniLM-L6-v2",
    model_kwargs={
        "device": "cpu",
        "local_files_only": True
    },
    encode_kwargs={"normalize_embeddings": True}
)

vectors = embeddings.embed_documents(chunks)
print(f"Created {len(vectors)} embeddings, dim={len(vectors[0])}")

# Part 4 - Create vector store
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="w2_chunks")

# Stable IDs for each chunk
ids = [f"chunk_{i}" for i in range(len(chunks))]
metadatas = [{"source": "W2.pdf", "chunk_index": i} for i in range(len(chunks))]

# Store text + vectors in Chroma
collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=vectors,
    metadatas=metadatas
)

print(f"Stored {collection.count()} chunks in Chroma")

# Example retrieval
query = "What are type and instance in NLP?"
q_vec = embeddings.embed_query(query)

results = collection.query(
    query_embeddings=[q_vec],
    n_results=3
)

print("\nTop matches:")
for i, doc in enumerate(results["documents"][0], start=1):
    print(f"\nResult {i}:\n{doc[:400]}...")
    
query = "What are type and instance in NLP?"
q_vec = embeddings.embed_query(query)

results = collection.query(
    query_embeddings=[q_vec],   # vector similarity search
    n_results=5,
    include=["documents", "metadatas", "distances"]
)

for i, (doc, meta, dist) in enumerate(
    zip(results["documents"][0], results["metadatas"][0], results["distances"][0]),
    start=1
):
    print(f"\nResult {i}")
    print(f"distance: {dist:.4f}")   # lower is more similar
    print(f"meta: {meta}")
    print(doc[:400], "...")
    
    # Part 5 - RetrievalQA (additive, does not replace previous parts)
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_classic.chains import RetrievalQA

# Reuse the same persisted Chroma collection you already built
vectorstore_lc = Chroma(
    collection_name="w2_chunks",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore_lc.as_retriever(search_kwargs={"k": 3})
llm = ChatOllama(model="llama3.1:8b", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

question = "What are the types of morphemes in english?"
result = qa_chain.invoke({"query": question})

print("\nRAG answer:")
print(result["result"])

print("\nRetrieved chunks:")
for i, d in enumerate(result["source_documents"], start=1):
    print(f"{i}. {d.metadata}")