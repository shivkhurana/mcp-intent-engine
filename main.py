from fastapi import FastAPI
from pydantic import BaseModel
from src.mcp_orchestrator import MCPOrchestrator
from src.monitoring import Monitoring
import uvicorn

class QueryRequest(BaseModel):
    query: str

app = FastAPI()
mcp = MCPOrchestrator()
monitor = Monitoring()

@app.post('/api/predict')
async def predict(request: QueryRequest):
    start = monitor.start_timer()
    intent, confidence = mcp.predict(request.query)
    latency = monitor.end_timer(start)
    monitor.track_prediction(latency, confidence)
    return {"intent": intent, "confidence": confidence}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)