import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from src.data_gen import SyntheticStore
from src.recommender import Recommender

# --- Configuration & Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("app.log"),  # Saves to app.log in your root folder
        logging.StreamHandler()         # Still prints to the terminal
    ]
)
logger = logging.getLogger(__name__)

# Global placeholder for the engine
reco_engine: Recommender = None #type: ignore

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles the application startup and shutdown.
    Ensures the Recommender is fully loaded before the API accepts requests.
    """
    global reco_engine
    logger.info("Initializing Synthetic Data and Recommender Engine...")
    
    try:
        # Generate/Load Data
        # We use a substantial number of interactions to ensure similarity maps are rich
        store = SyntheticStore(num_users=100, num_products=50, num_interactions=2000)
        u_df, p_df, i_df = store.run()
        
        # Initialize the 'Brain'
        reco_engine = Recommender(u_df, p_df, i_df)
        
        logger.info("Recommender Engine Ready for Inference")
        yield  # API is now running and healthy
        
    except Exception as e:
        logger.error(f"Failed to initialize engine: {e}")
        raise e
    finally:
        logger.info("Shutting down. Cleaning up resources...")

# Create the FastAPI instance with the lifespan manager
app = FastAPI(
    title="Retail Recommender API",
    description="A weighted co-occurrence recommendation engine with cold-start fallbacks.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/", tags=["Health"])
def health_check():
    """Service health check endpoint."""
    return {
        "status": "online", 
        "engine_loaded": reco_engine is not None
    }

@app.get("/recommend/{user_id}", tags=["Inference"])
@app.get("/recommend/{user_id}", tags=["Inference"])
def get_recommendations(user_id: str, k: int = Query(default=5, ge=1, le=20)):
    if reco_engine is None:
        raise HTTPException(status_code=503, detail="Engine unavailable")
        
    # checking if user_id is in users_df, 
    # we let the engine handle the 'Cold Start' logic internally.
    try:
        recommendations = reco_engine.get_recommendations(user_id, top_k=k)
        
        # We can add a flag to the response to tell the client if this was a cold start
        is_cold_start = user_id not in reco_engine.interactions_df['user_id'].values
        
        return {
            "user_id": user_id,
            "recommendations": recommendations,
            "count": len(recommendations),
            "status": "cold_start" if is_cold_start else "personalized"
        }
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Internal inference error.")