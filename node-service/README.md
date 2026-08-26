# Node ML Proxy

This small Express service forwards prediction requests to the FastAPI ML service and returns the prediction JSON to a frontend.

Setup

1. From the project root, change into `node-service` and install dependencies:

```bash
cd node-service
npm install
```

2. Copy `.env.example` to `.env` and adjust `FASTAPI_URL` if necessary.

Run

Start the FastAPI service first (see project root instructions), then run:

```bash
npm start
```

Test

Integration tests require the FastAPI server to be running. From `node-service`:

```bash
npm test
```
