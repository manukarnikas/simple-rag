import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# load pdf
def loadPdf(pdf_path):
    if not os.path.exists(pdf_path):
        print('Pdf file not found in path!')
        return
    else:
        print('Pdf file found at path')
        reader = PdfReader(pdf_path)
        text=""
        for page in reader.pages:
            extracted = page.extract_text();
            if extracted:
                text+=extracted + "\n"
        return text

# # chunk text
# def chunkText(text, chunk_size = 500, overlap = 50):
#     chunks = []
#     start = 0
#     while start<len(text):
#         end = start + chunk_size
#         chunk = text[start:end]
#         chunks.append(chunk)
#         start = start + chunk_size - overlap
#     return chunks

# chunk text : better chunking strategy 
def chunkText(text, chunk_size=400):
    paragraphs = text.split("\n")
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) < chunk_size:
            current += para + "\n"
        else:
            chunks.append(current.strip())
            current = para + "\n"
    if current:
        chunks.append(current.strip())
    return chunks

# embed chunks
def embedChunks(chunks, model):
    embeddings = model.encode(chunks)
    return embeddings

# # store in faiss index 
# def createFaissIndex(embeddings):
#     dim = embeddings.shape[1]
#     index = faiss.IndexFlatL2(dim)
#     faiss.normalize_L2(embeddings)
#     index.add(np.array(embeddings))
#     return index

# store in faiss index : added normalization
def createFaissIndex(embeddings):
    embeddings = np.array(embeddings).astype("float32")
    
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  

    index.add(embeddings)
    return index

# # search
# def search(query, model, index, chunks, k=3):
#     query_embedding = model.encode([query])
#     distances, indices = index.search(query_embedding, k)
#     results = [chunks[i] for i in indices[0]]
#     return results

# search # aded normalization to query 
def search(query, model, index, chunks, k=5):
    query_embedding = model.encode([query]).astype("float32")
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, k)
    return [chunks[i] for i in indices[0]]

def generate_answer(query, context_chunks, client):
    context = "\n\n".join(context_chunks)

    prompt = f"""
    Answer the question using ONLY the context below.
    If the answer is not in the context, say "I don't know".

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content



# main function
def main():

    # Load Pdf
    print("Loading pdf")
    pdf_path='sample.pdf'
    text = loadPdf(pdf_path)
    # print("\n=== EXTRACTED TEXT SAMPLE ===\n")
    # print(text[:1000])
    # print("\n============================\n")

    # chunk text
    print("Chunk Text")
    if not text:
        print("No text extracted from PDF.")
        return
    else:
        chunks = chunkText(text)
    # print(f"\nTotal chunks: {len(chunks)}")
    # print("\n=== SAMPLE CHUNK ===\n")
    # print(chunks[0])

    # create embeddings 
    print("Create embeddings")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedChunks(chunks, embedding_model)

    #store in faiss
    print("Store in faiss")
    index = createFaissIndex(embeddings)

    print("\n✅ RAG system ready! Ask questions (type 'exit' to quit)\n")

    # Query loop
    while True:
        query = input("❓ Your question: ")

        if query.lower() == "exit":
            print("👋 Goodbye!")
            break

        # Retrieve
        relevant_chunks = search(query, embedding_model, index, chunks)
        # print("\n🔍 Retrieved chunks:\n")
        # for i, chunk in enumerate(relevant_chunks):
        #     print(f"\n--- Chunk {i+1} ---\n{chunk}\n")

        # Generate answer
        api_key= os.environ["OPENAI_API_KEY"]
        client = OpenAI(api_key=api_key)
        answer = generate_answer(query, relevant_chunks, client)

        print("\n🤖 Answer:")
        print(answer)
        print("\n" + "-"*50 + "\n")

# start
if __name__ == "__main__":
    main()
