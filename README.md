# nanoVLM — a compact vision-language model, from implementation to deployment

A small **vision-language model (VLM)** that takes an image and a text prompt and generates an answer.
The model (~460M parameters) was implemented in PyTorch from a skeleton codebase, trained on a GPU supercomputer, evaluated on the **MMStar** benchmark and deployed as a **FastAPI** service with a **Gradio** chat interface, packaged with **Docker** and hosted on **Google Cloud**. The deployed API serves **our own trained model**, not an off-the-shelf one.

> Project carried out as part of the *Advanced AI* course of the ModIA engineering programme (INSA Toulouse / INP-ENSEEIHT).

---

## 🧠 Architecture

```mermaid
flowchart LR
    A[Image 512×512] --> B[Vision encoder<br/>SigLIP2-base ViT<br/>1024 tokens × 768]
    B --> C[Modality projector<br/>pixel shuffle ×4 + linear<br/>64 tokens × 960]
    P[Text prompt] --> D
    C --> D[Language model<br/>SmolLM2-360M-Instruct]
    D --> E[Generated answer]
```

| Component | Model | Key details |
|---|---|---|
| Vision encoder | `google/siglip2-base-patch16-512` (~86M params) | 512×512 image → 1,024 patches of dimension 768 |
| Modality projector | Pixel shuffle (factor 4) + bias-free linear layer | 1,024 × 768 → 64 × 12,288 → **64 tokens × 960**; trained from scratch |
| Language model | `HuggingFaceTB/SmolLM2-360M-Instruct` (~362M params) | 32 blocks, grouped-query attention (15 query heads, 5 KV heads), rotary embeddings, SwiGLU MLP, tied embeddings |

Each image becomes 64 visual tokens that replace the `<|image|>` placeholders in the language model's input sequence.

**Why pixel shuffle?** Feeding 1,024 visual tokens to a small LLM would be costly and would crowd out the text context. Pixel shuffle regroups neighbouring patches into a single, richer token, dividing the sequence length by 16 while keeping the visual information.

## ⚙️ What was done

### 1. Implementation
- Vision Transformer (patch embeddings, attention, MLP, blocks) and language model (RMSNorm, grouped-query attention, SwiGLU MLP, KV cache) written in PyTorch.
- Layer names match the HuggingFace checkpoints exactly, so the pretrained SigLIP2 and SmolLM2 weights load directly.
- Modality projector designed and implemented from scratch.

### 2. Testing
A test suite checks every component on CPU with tiny configurations, then the full model with the real pretrained weights.
The key correctness check compares full-sequence generation with step-by-step decoding using the **KV cache**: both must give the same result.

### 3. Training
- Run on the **Turpan** GPU cluster (CALMIP).
- Mixed precision, gradient accumulation, gradient clipping, cosine learning-rate schedule with warmup.
- **One learning rate per component**:

| Component | Learning rate | Why |
|---|---|---|
| Modality projector | 5e-3 | Randomly initialised, must learn fast |
| Vision encoder | 5e-5 | Pretrained, only fine-tuned gently |
| Language model | 5e-5 | Pretrained, only fine-tuned gently |

- Data: **Flickr30k** for quick smoke tests, **The Cauldron** for full training.
- Optional MMStar validation during training, keeping the best checkpoint.

### 4. Evaluation
On the public validation split of **MMStar**, a multiple-choice visual question benchmark. Reported metrics: overall accuracy, number of invalid answers (no A/B/C/D found) and accuracy per category.

### 5. Deployment
```mermaid
flowchart LR
    U[User browser] -->|port 7860| G[Gradio UI<br/>chat + image upload]
    G -->|HTTP POST /chat| F[FastAPI API<br/>port 8000]
    F --> M[Our trained nanoVLM<br/>loaded once at startup]
```
- **The API serves our own trained nanoVLM**: the model code and the trained checkpoint are packaged in the API image, instead of an off-the-shelf HuggingFace model.
- **FastAPI API**: `GET /health` (also used as the Docker healthcheck) and `POST /chat` (conversation history, optional base64 image, temperature, max tokens). Interactive docs at `/docs`.
- **Gradio UI**: chat window, image upload, system prompt, temperature and history settings, latency shown under each answer.
- **Docker Compose** runs both services; the UI waits for the API to be healthy before starting.
- **Google Cloud**: hosted on a Compute Engine virtual machine, with firewall rules opening ports 8000 and 7860.

## 📊 Results

<!-- TODO Ikram : remplace par ton vrai score MMStar et ajoute une capture de l'interface Gradio dans docs/demo.png. -->

| Benchmark | Split | Metric | Score |
|---|---|---|---|
| MMStar | val | Accuracy | _to be added_ |

![Gradio demo](docs/demo.png)

*Our trained nanoVLM answering a question about an image through the Gradio interface (CPU inference, about 20 s per answer). The model identifies the main subject correctly but can still add details that are not in the image, a known limitation of small vision-language models.*

## 📁 Repository structure

```
nanovlm/
├── Project/
│   ├── models/
│   │   ├── vision_transformer.py   # ViT (SigLIP2)
│   │   ├── language_model.py       # LLM (SmolLM2)
│   │   └── modality_projector.py   # pixel shuffle + linear
│   ├── tests/                      # unit and pretrained-loading tests
│   ├── train.py                    # training script
│   ├── eval_mmstar.py              # MMStar evaluation
│   └── test_data_loading.py        # dataset check
├── vlm_deploy/
│   ├── api/
│   │   ├── models/                 # nanoVLM model code
│   │   ├── main.py                 # FastAPI app (/health, /chat)
│   │   ├── model.py                # loads the trained checkpoint, generates answers
│   │   ├── schemas.py              # request / response models
│   │   └── Dockerfile
│   ├── ui/
│   │   ├── app.py                  # Gradio chat interface
│   │   ├── client.py               # HTTP client to the API
│   │   └── Dockerfile
│   └── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

## 🚀 Run it

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

**Tests**
```bash
cd Project
uv run pytest tests/          # fast tests (CPU, no download)
uv run pytest -m slow         # full model with pretrained weights (~800 MB download)
```

**Training**
```bash
# Quick smoke test on Flickr30k
uv run python train.py --dataset_type flickr30k --max_steps 100 --batch_size 1

# Full training on The Cauldron
uv run python train.py --dataset_type cauldron --max_steps 10000
```

**Evaluation**
```bash
uv run python eval_mmstar.py \
    --checkpoint checkpoints/<your_checkpoint> \
    --dataset_local_path <path_to_mmstar> \
    --split val \
    --output_path eval_results/mmstar.json
```

**Deployment (API + chat interface)**

<!-- TODO Ikram : indique où télécharger le checkpoint (ex. HuggingFace Hub) et dans quel dossier le placer. -->
The trained checkpoint is not stored in this repository (too large for GitHub). Place it in `vlm_deploy/checkpoints/` before building.

```bash
cd vlm_deploy
docker compose up --build
```
Then open `http://localhost:7860` for the chat interface, or `http://localhost:8000/docs` for the API.

## 🛠️ Tech stack

PyTorch · HuggingFace weights · SigLIP2 · SmolLM2 · pytest · uv · GPU cluster (Turpan) · FastAPI · Gradio · Docker Compose · Google Cloud (Compute Engine)

## 👥 Team

Team project (3 students). **My contributions: model training and deployment** (FastAPI, Gradio, Docker, Google Cloud).

## 📚 References

- Course project page: [Advanced AI — Build a Vision-Language Model](https://paulnovello.github.io/Advanced-AI/project/)
- Deployment practical: [PP8 — VLM chatbot deployment](https://paulnovello.github.io/Advanced-AI/practicals/pp8-deployment/)
- Pretrained models: SigLIP2 (Google) and SmolLM2 (HuggingFace)
