# Deploying a Scalable ML Pipeline with FastAPI

GitHub repo: https://github.com/ZionRog/Deploying-a-Scalable-ML-Pipeline-with-FastAPI-

This project trains a classification model on Census Bureau data, checks its
performance on slices of the data, and serves it through a FastAPI app.

## Setup (pip)

```
python -m venv fastapi
source fastapi/bin/activate        # Windows: fastapi\Scripts\activate
pip install -r requirements.txt
```

## Running the project

Train the model and write the slice metrics:

```
python train_model.py
```

Run the tests:

```
pytest -v
```

Start the API:

```
uvicorn main:app --reload
```

Then, in another terminal, send a sample request:

```
python local_api.py
```

## Files

- `train_model.py` - loads the data, splits it, trains the model, saves the
  model and encoder, and writes per-slice metrics to `slice_output.txt`.
- `ml/data.py` - data processing.
- `ml/model.py` - training, inference, saving/loading, and the metric functions.
- `main.py` - the FastAPI app (GET welcome message, POST for predictions).
- `local_api.py` - sends a GET and a POST request to the running API.
- `test_ml.py` - unit tests.
- `model_card.md` - model documentation.
