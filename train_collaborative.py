import pandas as pd
import scipy.sparse as sparse
import implicit
import pickle

def load_data():
    product_data = pd.read_parquet("dataset/products.parquet")
    interactions_data = pd.read_parquet("dataset/interactions.parquet")
    return product_data, interactions_data

def create_sparse_matrix(df_interactions):
    user_ids = df_interactions['userId'].astype('category')
    product_ids = df_interactions['productId'].astype('category')

    df_interactions['userIdx'] = user_ids.cat.codes
    df_interactions['productIdx'] = product_ids.cat.codes

    user_mapping = dict(enumerate(user_ids.cat.categories))
    product_mapping = dict(enumerate(product_ids.cat.categories))
    inv_product_mapping = {v: k for k, v in product_mapping.items()}
    inv_user_mapping = {v: k for k, v in user_mapping.items()}

    user_product_sparse_matrix = sparse.csr_matrix((
        df_interactions['interaction_weight'].astype(float),
        (df_interactions['userIdx'], df_interactions['productIdx'])
    ))

    mappings = {
        'user_mapping': user_mapping,
        'product_mapping': product_mapping,
        'inv_product_mapping': inv_product_mapping,
        'inv_user_mapping': inv_user_mapping
    }
    return user_product_sparse_matrix, df_interactions, mappings

#Training the model - Implicit Alternating Least Squares (ALS) model
def train_ials_model(sparse_matrix, factors=50, regularization=0.05, iterations=20):
    model = implicit.als.AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=42
    )
    model.fit(sparse_matrix)
    print("Model training completed.")
    return model

def recommend_for_user(model, user_item_matrix, user_idx, mappings, df_products, num_recommendations=5):
    ids, scores = model.recommend(
        user_idx,
        user_item_matrix[user_idx],
        N=num_recommendations,
        filter_already_liked_items=True
    )

    recommended_products = [mappings['product_mapping'][i] for i in ids]

    recommendations_df = pd.DataFrame({
        'productId':recommended_products,
        'score': scores
    }).merge(df_products[['productId', 'productName', 'price']], on='productId', how='left')

    return recommendations_df

if __name__ == "__main__":
    product_df, interactions_df = load_data()

    sparse_matrix, df_mapped, mappings = create_sparse_matrix(interactions_df)

    model = train_ials_model(sparse_matrix)

    # Test: Get recommendations for a specific user
    sample_user_idx = df_mapped['userIdx'].value_counts().index[0]
    sample_user_id = mappings['user_mapping'][sample_user_idx]

    print(f"Recommendations for user {sample_user_id}:")
    recommendations = recommend_for_user(model, sparse_matrix, sample_user_idx, mappings, product_df)
    print(recommendations[['productId', 'productName', 'price', 'score']])

    #Saving model for future use
    with open('models/trained_ials_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('models/mappings.pkl', 'wb') as f:
        pickle.dump(mappings, f)

    sparse.save_npz('models/user_product_sparse_matrix.npz', sparse_matrix)
    print("Model, mappings, and sparse matrix saved successfully.")



