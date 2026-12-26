import asyncio
import random

import aiohttp
from app.dataset import DATASET, Split
from app.schemas import ModelRequest, ModelResponse, tensor_to_base64

URL = "http://127.0.0.1:8888/predict"
MEAN_SEND_TIME_S = 6.0
SEND_TIME_VAR_S = 1.0

async def send_req():
    async with aiohttp.ClientSession() as session:
        while True:
            dataset = DATASET[Split.TEST]
            img_idx = random.randint(0, len(dataset))
            img, correct_idx = dataset[img_idx]
            req_data = ModelRequest(
                base64_img=tensor_to_base64(img), 
                height=img.shape[1],
                width=img.shape[2])
            
            try:      
                async with session.post(URL, json=req_data.model_dump()) as response:
                    resp_json = await asyncio.wait_for(response.json(), timeout=10.0)
                    if response.status != 200:
                        print(f"returned status {response.status}: {resp_json}")
                    else:
                        resp_struct = ModelResponse.model_validate(resp_json)
                        print(
                            f"img #{img_idx} "
                            + ("correct" if correct_idx == resp_struct.cls_id else "incorrect")
                            + f": expected {correct_idx}, predicted {resp_struct.cls_id}, confidence {(resp_struct.conf):.4f}")

            except TimeoutError:
                print("timed out")
            except Exception as e:
                print("generic error", e)

            await asyncio.sleep(max(0.5, random.gauss(MEAN_SEND_TIME_S, SEND_TIME_VAR_S)))


if __name__ == "__main__":
    loop = asyncio.EventLoop()

    loop.create_task(send_req())
    loop.run_forever()
    