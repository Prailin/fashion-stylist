import os
import pickle
import numpy as np
from model.fashion_embedder import FashionEmbedder
from sklearn.metrics.pairwise import cosine_similarity

class FashionSearchEngine:
    def __init__(self, embed_folder="embeddings/"):
        self.embedder = FashionEmbedder()

        # Load saved embeddings & filenames
        self.vectors = np.load(os.path.join(embed_folder, "vectors.npy"))
        with open(os.path.join(embed_folder, "filenames.pkl",), "rb") as f:
            self.filenames = pickle.load(f)

        print(f"✅ Loaded {len(self.filenames)} items")

    def search(self, query_image, top_k=5):
        # Encode query image
        query_vec = self.embedder.encode_image(query_image).cpu().numpy()

        # Compute similarity scores
        scores = cosine_similarity(query_vec, self.vectors)[0]

        # Get top matches
        top_idx = scores.argsort()[-top_k:][::-1]
        return [(self.filenames[i], float(scores[i])) for i in top_idx]
