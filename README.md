# nanoVLM — a compact vision-language model, from implementation to deployment
 
A small **vision-language model (VLM)** that takes an image and a text prompt and generates an answer, in the spirit of open models such as SmolVLM.
The model (~460M parameters) was implemented in PyTorch, trained on a GPU supercomputer, evaluated on the **MMStar** benchmark and deployed as a **FastAPI** service with a **Gradio** web interface, packaged with **Docker** on **Google Cloud**.
 
> Project carried out as part of the *Advanced AI* course of the ModIA engineering programme (INSA Toulouse / INP-ENSEEIHT).
 
---
 
## 🧠 Architecture
 
```mermaid
flowchart LR
    A[Image 512×512] --> B[Vision encoder<br/>SigLIP2-base ViT<br/>1024 tokens × 768]
    B --> C[Connector<br/>pixel shuffle ×4 + linear<br/>64 tokens × 960]
    P[Text prompt] --> D
    C --> D[Language model<br/>SmolLM2-360M-Instruct]
    D --> E[Generated answer]
```
 
| Component | Model | Role |
|---|---|---|
| Vision encoder | SigLIP2-base (ViT, ~86M params) | Turns a 512×512 image into 1,024 patch tokens of dimension 768 |
| Connector | Pixel shuffle (factor 4) + bias-free linear layer | Compresses the 1,024 visual tokens into **64 tokens** of dimension 960, the LLM's hidden size |
| Language model | SmolLM2-360M-Instruct (~362M params) | The 64 visual tokens replace the `<|image|>` placeholders in the prompt; the LLM generates the answer |
 
**Why pixel shuffle?** Feeding 1,024 visual tokens to a small LLM would be costly and dilute the text context. Pixel shuffle regroups neighbouring patches into a single, richer token, dividing the sequence length by 16 while keeping the visual information.
 
## ⚙️ What was done
 
1. **Implementation**: the ViT, the connector and the LLM were written from scratch in PyTorch, with layer names matching the HuggingFace checkpoints so that the pretrained weights load directly. Unit tests check each component, then the full model with real weights.
2. **Training**: on the **Turpan** GPU cluster (CALMIP), with **different learning rates per component**: higher for the randomly initialised connector, lower for the pretrained ViT and LLM so they are only fine-tuned.
3. **Evaluation**: on the **MMStar** benchmark (multiple-choice visual questions), reporting overall accuracy, invalid answers and accuracy per category.
4. **Deployment**: a **FastAPI** endpoint serving the model and a **Gradio** interface to try it in the browser, both containerised with **Docker** and deployed on **Google Cloud**.
 
## 📊 Results
 
<!-- TODO Ikram : remplacer par tes vrais résultats MMStar (accuracy globale, éventuellement 2-3 catégories) et ajouter une capture de l'interface Gradio. -->
 
| Benchmark | Metric | Score |
|---|---|---|
| MMStar (validation) | Accuracy | _to be added_ |
 
![Gradio demo](docs/demo.png)
 
## 🚀 Run it
 
<!-- TODO Ikram : adapter les commandes aux vrais noms de fichiers du dossier vlm_deploy (Dockerfile, port, nom du script). -->
 
```bash
# Build the image
docker build -t nanovlm ./vlm_deploy
 
# Run the API + Gradio interface
docker run -p 8000:8000 nanovlm
```
 
Then open `http://localhost:8000` in your browser.
 
## 🛠️ Tech stack
 
PyTorch · HuggingFace (pretrained weights) · SigLIP2 · SmolLM2 · GPU cluster (Turpan) · FastAPI · Gradio · Docker · Google Cloud
 
## 👥 Team
 
Team project (3 students). **My contributions: model training and deployment** (FastAPI, Gradio, Docker, Google Cloud).
 
## 📚 References
 
- Course project page: [Advanced AI — nanoVLM project](https://paulnovello.github.io/Advanced-AI/project/)
- SmolVLM, SigLIP2 and SmolLM2 models from HuggingFace
 
