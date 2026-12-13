# Transformers and LLMs

This project explores **Abductive Natural Language Inference (αNLI)** using randomly initialized and pretrained Transformer architectures, as well as a large language model (LLM).

The task is based on the *Abductive Reasoning in Narrative Text (ART)* dataset. Given two observations describing events at different points in time and two candidate hypotheses, the model must identify which hypothesis provides the more plausible explanation connecting the observations.

The project uses a [modified version of ART](https://huggingface.co/datasets/amarfurt/art-nlp-hs26), provided for the HSLU NLP course, with custom training, validation, and test splits.

Three models are compared:

- **Random BERT:** Randomly initialized BERT-base encoder with a two-layer classification head.
- **Pretrained BERT:** Pretrained BERT-base-uncased encoder with a two-layer classification head. Both the encoder and classification head are fine-tuned.
- **Apertus-8B-Instruct:** Pretrained large language model using zero-shot prompting, direct logit scoring, and hypothesis-order ensembling with 8-bit quantization.

## Results

The best configurations were selected based on validation accuracy and subsequently evaluated on the held-out test set.

| Model | Training Accuracy | Validation Accuracy | Test Accuracy |
|---|---:|---:|---:|
| Random BERT | 80.37% | 67.20% | 53.20% |
| Pretrained BERT | **99.64%** | **85.30%** | 58.09% |
| Apertus-8B-Instruct | 81.80% | 83.40% | **68.02%** |


### Best Hyperparameter Configurations

| Hyperparameter | Random BERT | Pretrained BERT |
|---|---:|---:|
| Encoder learning rate | 0.00001 | 0.0001 |
| Classifier learning rate | 0.0001 | 0.001 |
| Batch size | 128 | 128 |
| Classifier dropout | 0.2 | 0.3 |
| Classifier hidden dimension | 128 | 256 |
| Weight decay | 0.05 | 0.1 |
| Warmup fraction | 0.2 | 0.1 |
| Early stopping patience | 3 | 3 |
| Best epoch | 11 | 4 |

Both BERT models were trained using the AdamW optimizer, a OneCycleLR learning rate scheduler, cross-entropy loss, and random seed 42, with a maximum of 15 epochs.

The complete training configurations are available in [config/final_models.yaml](config/final_models.yaml).

Apertus uses the [zero-shot prompt](src/prompts/zero_shot.txt) with hypothesis-order ensembling. Each sample is evaluated twice with reversed hypothesis positions. The resulting probabilities are aligned and averaged before selecting the final prediction.

Training and validation curves, best validation accuracies and corresponding validation losses, prompt engineering experiments, and final test results are documented in the [W&B saved workspace](https://forge.coreweave.com/wandb/nlp-hs26-timo-ryser/nlp-art-project-2/workspace?nw=dbp5etoiwjk).

## Setup

**Requirements:**

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- Weights & Biases (W&B) account
- CUDA-compatible GPU with sufficient memory for BERT training and 8-bit Apertus inference

Run all commands from the repository root. Internet access is required to download dependencies, the dataset, pretrained models, and W&B artifacts.

Install dependencies and configure W&B:

```sh
uv sync --locked
uv run wandb login
```

Copy `.env.example` to `.env` in the repository root and configure your W&B entity and project:

```dotenv
WANDB_ENTITY=YOUR_WANDB_ENTITY
WANDB_PROJECT=nlp-art-project-2
```

The commands below load these settings using `--env-file .env`.

## Reproduce the Results

Run the complete pipeline:

```sh
uv run --locked --env-file .env python pipeline.py --mode full
```

The pipeline performs the following steps:

1. **Preprocessing:** Downloads the `amarfurt/art-nlp-hs26` dataset and tokenizes the training, validation, and test splits using the BERT-base-uncased tokenizer.
2. **Training:** Trains both BERT models using the configurations in `config/final_models.yaml` and saves their respective checkpoint to W&B.
3. **Evaluation:** Evaluates both BERT checkpoints and Apertus on the training, validation, and test sets.

Processed data is saved in `data/processed/`, local checkpoints in `checkpoints/`, and evaluation results in `evaluation_results/`.

Training metrics, model artifacts, and evaluation results are logged to the configured W&B project. The pipeline automatically generates the training run IDs and temporarily updates `config/evaluation.yaml` with the corresponding run IDs and W&B project information.

The original evaluation configuration is restored after evaluation.

Exact results may vary slightly depending on hardware and the PyTorch environment.

## Rerun Individual Stages

### Evaluation Only

To evaluate the original BERT checkpoints and Apertus without retraining, run:

```sh
uv run --locked --env-file .env python pipeline.py --mode evaluate
```

The pipeline preprocesses the dataset if necessary, downloads the original BERT checkpoints from W&B, and evaluates all three models using the settings in [config/evaluation.yaml](config/evaluation.yaml).

For this mode, `.env` must point to the W&B project containing the original checkpoints:

```dotenv
WANDB_ENTITY=nlp-hs26-timo-ryser
WANDB_PROJECT=nlp-art-project-2
```

Access to the original W&B project and its model artifacts is required, along with permission to log evaluation runs.

Both pipeline modes overwrite the local evaluation results.

### Error Analysis

The final evaluation results, including predictions, misclassified examples, and confusion matrices, are available in [evaluation_results/](evaluation_results/).

The following notebooks provide additional analysis:

- [Annotation Artifacts Exploration](notebooks/annotation_artifacts_exploration.ipynb): Analysis of potential annotation artifacts and lexical biases in the dataset.
- [Error Analysis](notebooks/error_analysis.ipynb): Analysis of negation bias, hypothesis similarity, lexical bias, and shared misclassifications across the three models.

The notebooks can be executed using the committed evaluation results without retraining the models or rerunning inference.

To launch JupyterLab with the additional notebook dependencies:

```sh
uv run --locked --with jupyterlab --with pandas jupyter lab
```

Open the notebooks from the `notebooks/` directory.

### Tests

Run the test suite:

```sh
uv run --locked pytest
```

The tests cover preprocessing, data loading, the BERT architecture, and hypothesis-order consistency.

## Author

Timo Ryser  
Lucerne University of Applied Sciences and Arts (HSLU)  
Natural Language Processing — HS26


## References

- Bhagavatula, C., et al. (2020). *Abductive Commonsense Reasoning*. International Conference on Learning Representations (ICLR). [Paper](https://arxiv.org/abs/1908.05739)
- HSLU NLP HS26. [Modified ART dataset on Hugging Face](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)
- Google. [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)
- Swiss AI Initiative. [Apertus-8B-Instruct-2509](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509)