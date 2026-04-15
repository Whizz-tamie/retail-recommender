import pytest
from fastapi.testclient import TestClient
from src.main import app

@pytest.fixture
def client():
    """
    Fixture that provides a TestClient with the lifespan context.
    The 'with' statement triggers the startup logic (data generation).
    """
    with TestClient(app) as c:
        yield c

def test_health_check(client):
    """Verify the API is online and the engine is loaded."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"
    assert response.json()["engine_loaded"] is True

def test_get_recommendations_success(client):
    """Test a successful recommendation flow for a valid user."""
    # SyntheticStore(num_users=100) always creates 'user_1'
    response = client.get("/recommend/user_1?k=3")
    assert response.status_code == 200
    
    data = response.json()
    assert data["user_id"] == "user_1"
    assert "recommendations" in data
    # Status should be 'personalized' because user_1 has interactions
    assert data["status"] == "personalized"
    assert len(data["recommendations"]) <= 3

def test_get_recommendations_cold_start_fallback(client):
    """
    Verify that an unknown user is NOT rejected with a 404,
    but instead receives a cold start popularity fallback.
    """
    new_user_id = "completely_new_user_999"
    response = client.get(f"/recommend/{new_user_id}")
    
    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == new_user_id
    assert data["status"] == "cold_start"
    assert isinstance(data["recommendations"], list)
    # Ensure we actually got some popular items back
    assert len(data["recommendations"]) > 0

def test_query_parameter_validation(client):
    """Test that FastAPI's Query validation (ge=1, le=20) works."""
    # Test k=0 (should fail because ge=1)
    response_low = client.get("/recommend/user_1?k=0")
    assert response_low.status_code == 422 
    
    # Test k=25 (should fail because le=20)
    response_high = client.get("/recommend/user_1?k=25")
    assert response_high.status_code == 422