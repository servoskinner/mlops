from base64 import decode, encodebytes
from io import BytesIO, StringIO

import torch
from pydantic import BaseModel, Field


class ModelRequest(BaseModel):
    base64_img : str
    width : int = Field(gt=0)
    height : int = Field(gt=0)
    

class ModelResponse(BaseModel):
    cls_id : int
    conf : float = Field(ge=0.0, le=1.0)


def base64_to_tensor(encoded : str, width : int, height : int) -> torch.Tensor:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be nonzero")
    decoded = BytesIO()
    encoded = StringIO(encoded)
    decode(encoded, decoded)
    arr = torch.frombuffer(decoded.getvalue(), dtype=torch.uint8).clone().detach()
    if len(arr) != width * height * 3:
        raise ValueError(f"decoded tensor size does not match resolution: {len(arr)} "
                         f"vs. {width} * {height} * 3 = {(width * height * 3)}")
    arr = arr.reshape((1, 3, width, height))
    return torch.as_tensor(arr, dtype=torch.float32) / 255.0


def tensor_to_base64(img : torch.Tensor) -> str:
    img = torch.as_tensor(img * 255.0, dtype=torch.uint8)
    img = img.detach().cpu().contiguous().numpy().tobytes()
    return encodebytes(img)