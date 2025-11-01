# import os
# import numpy as np
# import pickle
# from model.fashion_embedder import FashionEmbedder

# IMAGE_FOLDER = "data/images/"
# EMBED_FOLDER = "embeddings/"

# embedder = FashionEmbedder()

# embeddings = []
# filenames = []

# for file in os.listdir(IMAGE_FOLDER):
#     print("Found file:", file)   # debugging line
#     if file.lower().endswith((".jpg", ".jpeg", ".png")):
#         img_path = os.path.join(IMAGE_FOLDER, file)
#         vector = embedder.encode_image(img_path)

#         embeddings.append(vector.cpu().numpy())
#         filenames.append(file)

# embeddings = np.vstack(embeddings)

# np.save(EMBED_FOLDER + "vectors.npy", embeddings)

# with open(EMBED_FOLDER + "filenames.pkl", "wb") as f:
#     pickle.dump(filenames, f)

# print("✅ Embeddings saved!")

import os
import numpy as np
import pickle
from model.fashion_embedder import FashionEmbedder 


IMAGE_FOLDER = "data/images/"
EMBED_FOLDER = "embeddings/"

# ✅ Create embeddings folder if not exist
os.makedirs(EMBED_FOLDER, exist_ok=True)

embedder = FashionEmbedder()

embeddings = []
filenames = []

print("\n📦 Starting embedding generation...\n")

for file in os.listdir(IMAGE_FOLDER):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(IMAGE_FOLDER, file)
        print(f"🖼️ Processing: {file}")

        vector = embedder.encode_image(img_path)

        embeddings.append(vector.cpu().numpy())
        filenames.append(file)

# ✅ Convert to array only if not empty
if embeddings:
    embeddings = np.vstack(embeddings)

    np.save(os.path.join(EMBED_FOLDER, "vectors.npy"), embeddings)

    with open(os.path.join(EMBED_FOLDER, "filenames.pkl"), "wb") as f:
        pickle.dump(filenames, f)

    print("\n✅ Embeddings saved at:", EMBED_FOLDER)
    print(f"📁 Total images processed: {len(filenames)}")
else:
    print("⚠️ No images found or embeddings list empty.")

