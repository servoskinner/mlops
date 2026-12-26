FROM    python:3.13

WORKDIR /root/app
COPY    uv.lock pyproject.toml ./

RUN     pip install uv
RUN     uv sync --frozen

COPY    app/* ./
COPY    vision_model.pt ../

ENV     PATH="/root/app/.venv/bin:$PATH"

WORKDIR /root
ENTRYPOINT [ "python", "/root/app/server.py" ]