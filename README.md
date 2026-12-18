# SuperKart Sales Forecast – MLOps Pipeline

End-to-end MLOps pipeline that predicts product-store revenue for SuperKart and
redeploys automatically on every push to `main`.

| Stage | Script | Output |
|---|---|---|
| Data registration | `model_building/data_register.py` | Raw data in HF dataset repo |
| Data preparation | `model_building/prep.py` | Cleaned `train.csv` / `test.csv` in HF dataset repo |
| Training & registration | `model_building/train.py` | Best tuned model + model card in HF model hub |
| Hosting | `hosting/hosting.py` | Streamlit app on a HF Docker Space |
| Orchestration | `.github/workflows/pipeline.yml` | GitHub Actions runs all of the above in order |

```
superkart_project/
├── .github/workflows/pipeline.yml
├── data/SuperKart.csv
├── model_building/
│   ├── data_register.py
│   ├── prep.py
│   └── train.py
├── deployment/
│   ├── Dockerfile
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
├── hosting/hosting.py
└── requirements.txt
```

## Setup
1. Set `HF_USER` in `.github/workflows/pipeline.yml` to your Hugging Face username.
2. Add a Hugging Face **write** token as the repo secret `HF_TOKEN`.
3. Push to `main` – the workflow does the rest.

## Links
- Hugging Face Space: https://huggingface.co/spaces/TylerShiv77/superkart-sales-forecast
- Model: https://huggingface.co/TylerShiv77/superkart-sales-model
- Dataset: https://huggingface.co/datasets/TylerShiv77/superkart-sales-dataset
