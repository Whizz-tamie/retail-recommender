import pytest
import pandas as pd
from src.data_gen import SyntheticStore

@pytest.fixture
def store_data():
    """Fixture to initialize store and generate data once for all tests."""
    num_u, num_p, num_i = 50, 20, 200
    store = SyntheticStore(num_users=num_u, num_products=num_p, num_interactions=num_i)
    u_df, p_df, i_df = store.run()
    return u_df, p_df, i_df

def test_dataframe_shapes(store_data):
    """Ensure the generated DataFrames have the correct number of rows."""
    u_df, p_df, i_df = store_data
    assert len(u_df) == 50
    assert len(p_df) == 20
    assert len(i_df) == 200

def test_column_existence(store_data):
    """Verify all required columns are present for the Recommender."""
    u_df, p_df, i_df = store_data
    
    expected_u = {'user_id', 'preferred_category'}
    expected_p = {'product_id', 'category', 'price'}
    expected_i = {'user_id', 'product_id', 'event_type', 'timestamp'}
    
    assert expected_u.issubset(u_df.columns)
    assert expected_p.issubset(p_df.columns)
    assert expected_i.issubset(i_df.columns)

def test_unique_identifiers(store_data):
    """Check that IDs are unique in the base tables."""
    u_df, p_df, _ = store_data
    assert u_df['user_id'].is_unique
    assert p_df['product_id'].is_unique

def test_foreign_key_integrity(store_data):
    """Ensure every interaction points to a valid user and product."""
    u_df, p_df, i_df = store_data
    
    # All interaction user_ids must exist in users table
    assert i_df['user_id'].isin(u_df['user_id']).all()
    # All interaction product_ids must exist in products table
    assert i_df['product_id'].isin(p_df['product_id']).all()

def test_event_types(store_data):
    """Verify that only the three allowed event types are generated."""
    _, _, i_df = store_data
    allowed_events = {'view', 'click', 'purchase'}
    actual_events = set(i_df['event_type'].unique())
    assert actual_events.issubset(allowed_events)