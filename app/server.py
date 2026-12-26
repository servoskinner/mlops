import logging
import time

import fastapi
import torch
import uvicorn
from model import DEVICE, MODEL
from schemas import ModelRequest, ModelResponse, base64_to_tensor
from metrics import inc_errors, inc_requests, log_processing_time

LOGGER = logging.getLogger("VisionModel")

app = fastapi.FastAPI()
@app.post("/predict", response_model=ModelResponse)
def predict(req : ModelRequest) -> ModelResponse:
    inc_requests()
    try: 
        start_t = time.time_ns()
        with torch.no_grad():
            tensor = base64_to_tensor(req.base64_img, width=req.width, height=req.height).to(DEVICE)
            if len(tensor.shape) != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
                raise fastapi.HTTPException(fastapi.status.HTTP_400_BAD_REQUEST, detail=f"wrong dims: {tensor.shape}")

            pred = torch.sigmoid(MODEL(tensor))
            pred = pred.cpu().numpy()

        time_elapsed_ms = float(time.time_ns() - start_t) / 1_000_000.0
        log_processing_time(time_elapsed_ms / 1000.0)
        class_id = pred.argmax(axis=-1)[0]
        LOGGER.info(f"Processed request: {time_elapsed_ms:.3f} ms elapsed")

        resp = ModelResponse(cls_id=class_id, conf=pred[0, class_id])
        return resp
        
    except Exception as e:
        inc_errors()
        LOGGER.warning(f"Error processing request: {e}")
        raise fastapi.HTTPException(fastapi.status.HTTP_400_BAD_REQUEST, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8888)