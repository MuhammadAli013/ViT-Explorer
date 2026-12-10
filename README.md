# ViT Explorer — From Pixels to Prediction

An interactive, architecture-first visualization tool for understanding **Vision Transformers (ViT)** from the input image to the final classification output.

Rather than treating a pretrained model as a black box, ViT Explorer lets you navigate its architecture, inspect intermediate tensors, and understand the mathematical operations that transform image patches into a prediction. The project combines a pretrained Hugging Face model, explicit PyTorch forward computations, and a local FastAPI web application.

**Current status:** v0.3.0 · Inference only · Under active development

![ViT Explorer desktop interface](docs/screenshots/architecture.png)

*Desktop interface preview with illustrative test tensors. Running the app locally produces actual model outputs for your selected image.*

## Motivation

I started this project to deepen my understanding of Vision Transformers and create a visual learning resource for others. My goal is to connect architectural diagrams and mathematical equations to the actual tensors produced inside a pretrained network, rather than just display its final predictions or attention maps.

## Features

- **Interactive architecture:** navigate 14 stages — initial embeddings, 12 transformer blocks, and the final classifier. Click individual operations or attention heads to inspect their outputs.
- **Tensor-level inspection:** see input and output shapes, equations, intermediate representations, and downloadable NumPy tensors.
- **Educational explanations:** movable windows explain the selected operation and visualization separately, with symbol definitions, tensor shapes, diagrams, and worked numerical examples.
- **Operation-specific visualizations:** inspect patch embeddings, positional similarity, Q/K/V projections, attention matrices, MLP activations, residual updates, and classification scores.
- **Spatial correspondence:** view the actual preprocessed input alongside 14 × 14 patch-level heatmaps, with matching patch boundaries.
- **Percentile-based display:** configurable clipping (98th percentile by default) improves visibility when extreme values dominate a heatmap, without modifying underlying tensors.
- **Local inference:** choose a sample image or upload your own. Intermediate tensors are cached for navigation without rerunning inference.
- **Numerical validation:** compare the reconstructed forward pass with the native Hugging Face implementation at the embedding stage, every encoder block, and the classifier.

## Model architecture

The default checkpoint is [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224), a ViT-B/16 model pretrained on ImageNet-21K and fine-tuned on ImageNet-1K.

| Specification | Value |
| --- | ---: |
| Input resolution | 224 × 224 RGB |
| Patch size | 16 × 16 |
| Spatial patches | 196 (14 × 14) |
| Sequence length | 197 (196 patches + CLS) |
| Hidden dimension | 768 |
| Transformer blocks | 12 |
| Attention heads per block | 12 |
| Features per attention head | 64 |
| MLP intermediate dimension | 3072 |
| Classification outputs | 1000 |

```mermaid
flowchart LR
    A[RGB image<br/>3 × 224 × 224] --> B[Patch projection<br/>196 × 768]
    B --> C[CLS + position<br/>197 × 768]
    C --> D[12 Transformer blocks<br/>197 × 768]
    D --> E[Final LayerNorm<br/>197 × 768]
    E --> F[CLS token<br/>768]
    F --> G[Classifier + softmax<br/>1000]
```

Inside each transformer block:

```mermaid
flowchart TD
    X[Input: 197 × 768] --> N1[LayerNorm 1]
    N1 --> Q[Q: 12 × 197 × 64]
    N1 --> K[K: 12 × 197 × 64]
    N1 --> V[V: 12 × 197 × 64]
    Q --> S[Scaled QK transpose + softmax<br/>12 × 197 × 197]
    K --> S
    S --> C[Attention × V<br/>12 × 197 × 64]
    V --> C
    C --> O[Concatenate + output projection<br/>197 × 768]
    O --> R1[Residual addition]
    X --> R1
    R1 --> N2[LayerNorm 2]
    N2 --> M1[Linear expansion<br/>197 × 3072]
    M1 --> GELU[GELU activation]
    GELU --> M2[Linear compression<br/>197 × 768]
    M2 --> R2[Residual addition]
    R1 --> R2
    R2 --> Y[Block output: 197 × 768]
```

Shapes above omit the batch dimension. Dropout is omitted from this overview because it is an identity operation during evaluation; the application exposes those stages too.

## What can you explore?

| Stage | Intermediate outputs and visualizations |
| --- | --- |
| Input and patch embedding | RGB patches, flattened pixel vectors, learned projection filters, patch feature responses |
| CLS and positional embedding | Learned CLS vector, positional vectors and similarities, embedding sequence |
| Layer normalization | Token-level statistics and normalized features |
| Q, K, V | Linear projections, head-wise representations, feature magnitude and selected-token activations |
| Self-attention | Raw scores, scaled scores, softmax weights, query-to-key spatial maps, weighted values |
| Multi-head output | Individual head context, concatenation and output projection |
| Residual connections | Feature updates and updated token representations |
| Feed-forward network | Linear expansion, GELU, compression, ranked neuron responses |
| Final classifier | Final normalization, CLS representation, logits and ImageNet probabilities |

### Understanding the mathematics

![Operation explanation panel](docs/screenshots/operation-explanation.png)

Each operation includes its input/output dimensions, purpose, equation, definitions of individual symbols, and a simplified numerical example. The architecture and explanation windows remain interactive while exploring an image.

### Understanding the visualization

![Visualization explanation panel](docs/screenshots/visualization-explanation.png)

For example, a **token feature magnitude** map reduces each 768-dimensional patch representation to its L2 norm. The 196 spatial values are then reshaped to a 14 × 14 grid, excluding the CLS token. This measures representation magnitude, not necessarily the importance of a patch for classification.

The screenshots above are interface previews using test tensors; plots in the running application use the selected image and pretrained model.

## Installation and usage

### Requirements

- Python 3.11 is recommended.
- PyTorch (CPU or CUDA build appropriate for your system).
- Hugging Face Transformers, FastAPI, NumPy, Pillow and Matplotlib.
- A desktop browser; the layout is optimized for a 1920 × 1080 display.

Install PyTorch using the [official installation instructions](https://pytorch.org/get-started/locally/) for your hardware, or use an existing working PyTorch environment. The remaining packages are listed in `requirements.txt`.

```bash
# From the repository root (the directory containing app.py)
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8000** in your browser.

Select a bundled image and click **Run inference**, or upload your own image. The first inference downloads the pretrained checkpoint if it is not already cached. Subsequent navigation uses the cached intermediate tensors. To stop the server, press `Ctrl+C`.

No Node.js, frontend build step, database, or hosted inference API is required.

### Optional settings (Linux/macOS shell)

```bash
# Force CPU inference
VIT_DEVICE=cpu python app.py

# Offline operation, after downloading the checkpoint and processor
VIT_OFFLINE=1 python app.py

# Use a different local port
VIT_PORT=8001 python app.py
```

You can also set `VIT_MODEL` to a compatible local ViT-B/16 checkpoint. The application is designed for the specified architecture, not arbitrary transformer models.

## Repository structure

```text
.
├── app.py              # FastAPI server and image/tensor endpoints
├── engine.py           # Model loading, explicit forward trace and validation
├── catalog.py          # Architecture and visualization metadata
├── lessons.py          # Operation descriptions and input shapes
├── teaching.py         # Equations, examples and visualization explanations
├── visuals.py          # Plot generation and percentile scaling
├── static/             # HTML, CSS and JavaScript interface
├── images/             # Sample images and source information
├── docs/screenshots/   # Interface previews
├── tests/              # Synthetic API and browser tests
├── requirements.txt
└── README.md
```

## Implementation and validation

The backend uses PyTorch to reconstruct the forward computations with the pretrained model's learned parameters. It records intermediate tensors from every encoder block, then runs the native Hugging Face model independently to check patch projection equivalence, embeddings, block outputs, attention row sums, and classifier logits. The application reports validation results before exposing the trace.

The trace is cached in CPU memory for one active image at a time. This design favors inspectability over high-throughput inference. The application is intended for a single local user, not a public production server.

Synthetic API and frontend tests are included. To run the API smoke test from the repository root:

```bash
python -m pip install httpx
python tests/smoke.py
```

These tests exercise the application with synthetic tensors; they are not a substitute for validating pretrained inference in your own environment. The app performs that check during inference.

## Limitations and future work

This is an evolving educational project. Currently it focuses on one pretrained image classification architecture and inference only. Attention weights and activation magnitudes are useful for inspecting the model, but neither alone establishes causal importance for its predictions.

Planned improvements include more intuitive architecture diagrams, richer explanations and visualization controls, and further refinements to the interactive interface. Comparisons with other vision transformer models may be explored in future versions.

## References and acknowledgments

- Dosovitskiy et al., [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), ICLR 2021.
- [Hugging Face ViT model and pretrained checkpoint](https://huggingface.co/google/vit-base-patch16-224)
- [Hugging Face Transformers — ViT implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/vit)
- [PyTorch](https://pytorch.org/) and [FastAPI](https://fastapi.tiangolo.com/)
- Sample image attribution is recorded in [`images/SOURCES.txt`](images/SOURCES.txt).

The pretrained model and third-party libraries are provided by their respective authors and remain subject to their own licenses.
