import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

class SyntheticStore:
    def __init__(
        self, 
        num_users: int = 100, 
        num_products: int = 150, 
        num_interactions: int = 4000
    ):
        self.num_users = num_users
        self.num_products = num_products
        self.num_interactions = num_interactions
        self.categories = ["electronics", "clothing", "sports", "home"]
        self.event_types = ["view", "click", "purchase"]
        self.event_probs = [0.6, 0.3, 0.1]
        
        # Placeholders for dataframes
        self.users_df = None
        self.products_df = None
        self.interactions_df = None

    def generate_users(self) -> pd.DataFrame:
        return pd.DataFrame({
            "user_id": [f"user_{i}" for i in range(self.num_users)],
            "preferred_category": np.random.choice(self.categories, size=self.num_users)
        })

    def generate_products(self) -> pd.DataFrame:
        return pd.DataFrame({
            "product_id": [f"product_{i}" for i in range(self.num_products)],
            "category": np.random.choice(self.categories, size=self.num_products),
            "price": np.round(np.random.uniform(5, 500, size=self.num_products), 2)
        })

    def generate_interactions(self, users: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
        interactions = []
        start_time = datetime.now()

        for i in range(self.num_interactions):
            user = users.sample(1).iloc[0]

            # Logic: 30% bias toward preferred category
            if random.random() < 0.3:
                candidate_products = products[products["category"] == user["preferred_category"]]
                
                # Safety check for empty categories
                if candidate_products.empty:
                    candidate_products = products
                
                product = candidate_products.sample(1).iloc[0]
            else:
                product = products.sample(1).iloc[0]

            event_type = np.random.choice(self.event_types, p=self.event_probs)
            timestamp = start_time + timedelta(seconds=i)

            interactions.append({
                "user_id": user["user_id"],
                "product_id": product["product_id"],
                "event_type": event_type,
                "timestamp": timestamp
            })
        return pd.DataFrame(interactions)

    def run(self):
        """Orchestrates the data generation process."""
        print(f"Generating {self.num_users} users and {self.num_products} products...")
        self.users_df = self.generate_users()
        self.products_df = self.generate_products()
        
        print(f"Simulating {self.num_interactions} interactions...")
        self.interactions_df = self.generate_interactions(self.users_df, self.products_df)
        
        return self.users_df, self.products_df, self.interactions_df

    def save(self, path: str = "./data"):
        """Saves the dataframes to CSV."""
        import os
        os.makedirs(path, exist_ok=True)
        self.users_df.to_csv(f"{path}/users.csv", index=False)
        self.products_df.to_csv(f"{path}/products.csv", index=False)
        self.interactions_df.to_csv(f"{path}/interactions.csv", index=False)
        print(f"Data saved to {path}/")

if __name__ == "__main__":
    store = SyntheticStore(num_users=50, num_products=100, num_interactions=1000)
    store.run()
    store.save()