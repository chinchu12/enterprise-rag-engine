
from sentence_transformers import SentenceTransformer

# Step 1: Load our pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Our example sentences
sentences = [
    "Employees receive 25 days of annual leave.",
    "How much vacation time do workers get?",
    "How do employees reset their password?"
]

# Step 3: Convert sentences into embeddings
embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

# Step 4: Explore the embeddings
print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

print("\nFirst 5 numbers of sentence A:")
print(embeddings[0][:5])

# Step 5: Compare semantic similarity
holiday_similarity = embeddings[0] @ embeddings[1]
password_similarity = embeddings[0] @ embeddings[2]

print("\nAnnual leave vs Vacation:")
print(round(float(holiday_similarity), 3))

print("\nAnnual leave vs Password:")
print(round(float(password_similarity), 3))
