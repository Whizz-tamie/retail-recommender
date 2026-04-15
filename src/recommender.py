import pandas as pd
import numpy as np
from typing import List

class Recommender:
    def __init__(self, users_df: pd.DataFrame, products_df: pd.DataFrame, interactions_df: pd.DataFrame):
        self.users_df = users_df
        self.products_df = products_df
        self.interactions_df = interactions_df
        
        # Define Weights
        self.weights = {"view": 1.0, "click": 3.0, "purchase": 10.0}
        
        # Pre-compute both logic paths at startup
        self.popularity_baseline = self._build_popularity_baseline()
        self.similarity_map = self._build_similarity_map()

    def _build_popularity_baseline(self) -> List[str]:
        """Ranks products by total weighted interaction score across all users."""
        if self.interactions_df.empty:
            return []
            
        df = self.interactions_df.copy()
        df['weight'] = df['event_type'].map(self.weights)
        
        popular_ids = (
            df.groupby('product_id')['weight']
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
        return popular_ids

    def _build_similarity_map(self) -> pd.DataFrame:
        """Computes a normalized product-to-product similarity matrix."""
        if self.interactions_df.empty:
            return pd.DataFrame(columns=['product_id_a', 'product_id_b', 'sim_score'])

        df = self.interactions_df.copy()
        df['weight'] = df['event_type'].map(self.weights)
        
        # Total weight per product (for normalization)
        product_norms = df.groupby('product_id')['weight'].sum()
        
        # Self-join to find co-occurring products
        pairs = df.merge(df, on='user_id', suffixes=('_a', '_b'))
        pairs = pairs[pairs['product_id_a'] != pairs['product_id_b']]
        
        if pairs.empty:
            return pd.DataFrame(columns=['product_id_a', 'product_id_b', 'sim_score'])

        # Group and sum weighted co-occurrences
        grouped = pairs.groupby(['product_id_a', 'product_id_b']).apply(
            lambda x: (x['weight_a'] * x['weight_b']).sum(),
            include_groups=False
        )
        
        # Handle reset_index for both Series and DataFrame returns
        if isinstance(grouped, pd.Series):
            co_occurrence = grouped.reset_index(name='co_weight')
        else:
            co_occurrence = grouped.reset_index().rename(columns={0: 'co_weight'})
        
        # Apply Cosine-like Normalization
        def normalize(row):
            norm_a = product_norms.get(row['product_id_a'], 1.0)
            norm_b = product_norms.get(row['product_id_b'], 1.0)
            # Use LaTeX for the core math logic: 
            # $$ \text{score} = \frac{W_{ab}}{\sqrt{W_a \times W_b}} $$
            return row['co_weight'] / (np.sqrt(norm_a) * np.sqrt(norm_b))
        
        co_occurrence['sim_score'] = co_occurrence.apply(normalize, axis=1)
        return co_occurrence

    def get_recommendations(self, user_id: str, top_k: int = 5) -> List[str]:
        # Identify User History
        user_history = self.interactions_df[self.interactions_df['user_id'] == user_id]
        
        # Fallback 1: Cold Start (No history at all)
        if user_history.empty:
            return self.popularity_baseline[:top_k]
        
        interacted_ids = user_history['product_id'].unique()
        
        # Generate and Rank Candidates
        candidates = self.similarity_map[self.similarity_map['product_id_a'].isin(interacted_ids)]
        
        if candidates.empty:
            # Fallback 2: Niche Island (History exists, but no similar items found)
            remaining_popular = [p for p in self.popularity_baseline if p not in interacted_ids]
            return remaining_popular[:top_k]
            
        recommendations = (
            candidates.groupby('product_id_b')['sim_score']
            .sum()
            .reset_index()
            .sort_values(by='sim_score', ascending=False)
        )
        
        # Filter out items the user has already seen
        recommendations = recommendations[~recommendations['product_id_b'].isin(interacted_ids)]
        
        return recommendations['product_id_b'].head(top_k).tolist()