import pandas as pd
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

def load_data():
    product_df = pd.read_parquet('dataset/products.parquet')
    return product_df

def generate_embeddings(df_products, model_name = 'all-MiniLM-L6-v2'):
    """
    Generates dense vector embeddings for product textual metadata.
    - Model: all-MiniLM-L6-v2 outputs 384-dimensional dense vectors.
    """
    model = SentenceTransformer(model_name)

    texts = df_products['metadata'].fillna('').tolist()

    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    faiss.normalize_L2(embeddings)

    return embeddings

def faiss_indexing(embeddings):
    dimensions = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimensions)
    index.add(embeddings)

    return index

def get_similar_products(product_id, index, product_to_idx, df_products, top_k = 5):

    if product_id not in product_to_idx:
        raise ValueError("f:Product ID {product_id} not found in index")

    idx = product_to_idx[product_id]

    query_vector = index.reconstruct(idx).reshape(1, -1)

    scores, indices = index.search(query_vector, top_k + 1)

    similar_indices = indices[0][1:]
    similarity_scores = scores[0][1:]

    results = df_products.iloc[similar_indices][['productId', 'productName', 'price']].copy()
    results['similarity_scores'] = similarity_scores
    return results

if __name__ == "__main__":
    df_products = load_data()
    print(df_products)

    #Bidirectional ID for index mapping
    product_to_idx = {pid: i for i, pid in enumerate(df_products['productId'])}
    idx_to_product = {i: pid for i, pid in enumerate(df_products['productId'])}

    embeddings = generate_embeddings(df_products)

    index = faiss_indexing(embeddings)

    sample_product_id = df_products['productId'].iloc[0]
    sample_title = df_products['productName'].iloc[0]

    similar_items = get_similar_products(sample_product_id, index, product_to_idx, df_products)

    print(similar_items[['productId', 'productName', 'price', 'similarity_scores']])

    #Persist Index and Mappings
    faiss.write_index(index, "models/faiss_index.bin")

    vector_mappings = {
        'product_to_idx': product_to_idx,
        'idx_to_product': idx_to_product
    }

    with open("models/vector_mappings.pkl", "wb") as f:
        pickle.dump(vector_mappings, f)

    print("Saved Index and Vector mappings")

    
