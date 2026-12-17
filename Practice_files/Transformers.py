from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "I am feeling sad",
    "I feel unhappy",
    "Python programming"
]

embeddings = model.encode(sentences)

print(embeddings)

