import pytest
import pandas as pd
import numpy as np
from src.recommender import Recommender

@pytest.fixture
def mock_data():
    """Create a controlled dataset to verify ranking and fallbacks."""
    users = pd.DataFrame({'user_id': ['u1', 'u2', 'u3', 'u4']})
    products = pd.DataFrame({'product_id': ['p1', 'p2', 'p3', 'p4', 'p5']})
    
    # Controlled interactions to test weights and similarity
    interactions = pd.DataFrame([
        # u1: Strong link between p1 and p2 (Double purchase)
        {'user_id': 'u1', 'product_id': 'p1', 'event_type': 'purchase'},
        {'user_id': 'u1', 'product_id': 'p2', 'event_type': 'purchase'},
        
        # u2: Weak link between p1 and p3 (Double view)
        {'user_id': 'u2', 'product_id': 'p1', 'event_type': 'view'},
        {'user_id': 'u2', 'product_id': 'p3', 'event_type': 'view'},
        
        # p5 is globally popular but not linked to p1
        {'user_id': 'u3', 'product_id': 'p5', 'event_type': 'purchase'},
    ])
    return users, products, interactions

def test_cold_start_fallback(mock_data):
    """Test that a new user gets the global popularity baseline."""
    u, p, i = mock_data
    reco = Recommender(u, p, i)
    
    # u4 has no history in the interactions table
    recommendations = reco.get_recommendations('u4', top_k=2)
    
    assert len(recommendations) > 0
    # p1 and p2 have weights of 10, p5 has 10. p1/p2 should be top.
    assert recommendations[0] in ['p1', 'p2', 'p5']

def test_no_self_recommendation(mock_data):
    """Ensure the user isn't recommended items they've already seen."""
    u, p, i = mock_data
    reco = Recommender(u, p, i)
    
    # u1 already bought p1 and p2
    recommendations = reco.get_recommendations('u1', top_k=5)
    
    assert 'p1' not in recommendations
    assert 'p2' not in recommendations

def test_weighting_impact(mock_data):
    """Verify 'purchase' creates stronger similarity than 'view'."""
    u, p, i = mock_data
    reco = Recommender(u, p, i)
    
    # If a user views p1, p2 should rank higher than p3 
    # because p1/p2 co-occurred via purchase, while p1/p3 was just views.
    # We use a dummy ID 'target' to act as a user who only viewed p1
    dummy_history = pd.concat([i, pd.DataFrame([{'user_id': 'target', 'product_id': 'p1', 'event_type': 'view'}])])
    reco_weighted = Recommender(u, p, dummy_history)
    
    recos = reco_weighted.get_recommendations('target')
    
    assert recos[0] == 'p2' # p2 is the "purchase" partner of p1

def test_niche_island_fallback(mock_data):
    """Test fallback when user history exists but has no similar items."""
    u, p, i = mock_data
    # u4 only interacted with p4. p4 has no co-occurrences.
    island_i = pd.concat([i, pd.DataFrame([{'user_id': 'u4', 'product_id': 'p4', 'event_type': 'view'}])])
    reco = Recommender(u, p, island_i)
    
    recos = reco.get_recommendations('u4')
    
    # Should not be empty; should provide popular items excluding p4
    assert len(recos) > 0
    assert 'p4' not in recos

def test_empty_interaction_table():
    """Ensure no crash when dataframes are empty."""
    u = pd.DataFrame({'user_id': ['u1']})
    p = pd.DataFrame({'product_id': ['p1']})
    i = pd.DataFrame(columns=['user_id', 'product_id', 'event_type', 'weight'])
    
    reco = Recommender(u, p, i)
    recos = reco.get_recommendations('u1')
    assert isinstance(recos, list)