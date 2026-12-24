# Comparative Study of Open Lightweight LLM Models
### Training, Compute Optimisation and Chatbot Response Quality

## Overview

This project investigates whether lightweight, open-weight Large Language Models (LLMs) can be adapted into domain-specific chatbots under limited computational resources.

Three models were fine-tuned and compared on an AWS Cloud Services FAQ dataset:

- **DeepSeek-R1-Distill-Qwen-1.5B**
- **GPT-Neo-1.3B**
- **TinyLlama-1.1B-Chat-v1.0**

The experiments used Transfer Learning, instruction tuning and Parameter-Efficient Fine-Tuning (PEFT) with Low-Rank Adaptation (LoRA). The models were evaluated in terms of training efficiency, GPU utilisation, loss and generated-answer quality.

The primary research question was whether a small organisation or individual could build a useful domain-specific assistant without training a model from scratch or relying entirely on paid, black-box AI services while benefiting from transfer learning.

## Objectives

- Build an AWS Cloud domain-specific chatbot using lightweight open-weight LLMs.
- Evaluate LoRA as a way to reduce the resources required for fine-tuning.
- Compare models in terms of training time, GPU utilisation and response quality.
- Evaluate generated answers using BLEU, ROUGE and Sentence-BERT (SBERT) semantic similarity.
- Investigate the feasibility and resource requirements of local and cloud deployment.

## Models Compared

| Model | Parameters | Role in the study |
|---|---:|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 1.5B | Primary model |
| GPT-Neo-1.3B | 1.3B | Comparative model |
| TinyLlama-1.1B-Chat-v1.0 | 1.1B | Comparative model |

## Dataset

The AWS FAQ dataset was collected by web-scraping **108 AWS product and service-related pages**.

| Dataset characteristic | Value |
|---|---:|
| Original samples | 7,255 |
| Unique samples after duplicate removal | 7,230 |
| Data fields | Source URL, Question, Answer |
| Data format for fine-tuning | Alpaca-style instruction format |

The FAQ records were transformed into instruction/input/output examples:

- `instruction`: Describes the task (answer an AWS FAQ question).
- `input`: Contains the AWS-related question.
- `output`: Contains the corresponding answer and source reference.

The data was cleaned, deduplicated and split using a stratified approach to preserve AWS service representation across the training, validation and test sets. The dissertation describes an 80:20 training and hold-out split, with the hold-out data divided into validation and test samples.

### Dataset exploration

The following charts are taken from the dissertation and illustrate question and answer length distributions, common terms, AWS service coverage and question types.

**Word and token count distributions** — most questions are relatively short, while answer lengths are more widely distributed and right-skewed.

**Common terms and AWS service coverage** — the word clouds highlight recurring AWS-related terms; the service chart shows the distribution of FAQs across AWS services.

**Question types** — “what” and “how” are the most frequent question openings in the dataset.

## Methodology

The research follows the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** framework:

1. **Business Understanding:** Define the need for an affordable AWS domain-specific assistant.
2. **Data Understanding:** Collect and explore AWS FAQ data; analyse word counts, token counts and service coverage.
3. **Data Preparation:** Clean and deduplicate records, then format the data into instruction/input/output examples.
4. **Modelling:** Fine-tune the selected pre-trained models using LoRA and instruction tuning.
5. **Evaluation:** Compare compute requirements, training behaviour and generated responses.
6. **Deployment:** Investigate local and cloud deployment feasibility.

## Fine-Tuning Approach

### Low-Rank Adaptation (LoRA)

LoRA was used as a PEFT method. The base model weights are frozen while smaller trainable low-rank matrices learn task-specific weight updates. This reduces the number of parameters that need to be updated during fine-tuning compared with full fine-tuning.

The experiments included comparisons of LoRA applied to different numbers of layers for DeepSeek, including 4-layer and 7-layer configurations.

### Instruction tuning

The FAQ dataset was formatted using an Alpaca-style schema with an instruction, input and output. This provided a consistent task format for fine-tuning and for presenting questions to the chatbot during inference.

### Experiment environment and settings

The experiments were run in Google Colab. The dissertation reports moving to an NVIDIA L4 GPU environment after memory errors on lower-resource configurations.

| Setting | Value |
|---|---:|
| LoRA rank (`r`) | 4 |
| LoRA alpha | 16 |
| Learning rate | 2e-4 |
| Epochs for DeepSeek and TinyLlama | 0.5 |
| Epochs for GPT-Neo | 0.25 |

GPT-Neo was evaluated for fewer epochs because its training time was substantially longer.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Deep learning | PyTorch |
| LLMs and model loading | Hugging Face Transformers |
| Fine-tuning | PEFT, LoRA |
| Data processing | Pandas, NumPy |
| Dataset handling | Hugging Face Datasets |
| Evaluation | BLEU, ROUGE, Sentence-BERT (SBERT) |
| Experiment environment | Google Colab |
| GPU | NVIDIA L4 |

## Evaluation

### Computational performance

The dissertation reports the following comparative training results:

| Model | Trainable parameters | Total parameters | Epochs | Training time (min) | Training GPU* | Total GPU* |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 1,089,536 | 1,778,177,536 | 0.5 | 31 | 12 | 20 |
| TinyLlama-1.1B-Chat-v1.0 | 1,162,400 | 1,101,174,784 | 0.5 | 23 | 6 | 15 |
| GPT-Neo-1.3B | 1,179,648 | 1,316,755,456 | 0.25 | 23 | 13 | 20 |

\*The dissertation labels these columns “Training GPU” and “Total GPU”; units are not specified in the reported table.

### Response-quality metrics

| Model | BLEU | ROUGE-1 | ROUGE-2 | SBERT |
|---|---:|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 0.0303 | 0.25025 | 0.0664 | 0.6266 |
| TinyLlama-1.1B-Chat-v1.0 | 0.0115 | 0.26008 | 0.0902 | 0.7069 |
| GPT-Neo-1.3B | 0.0118 | 0.19991 | 0.0676 | 0.6094 |

**Metric interpretation**

- **BLEU:** Measures n-gram precision against reference answers.
- **ROUGE-1 and ROUGE-2:** Measure unigram and bigram overlap.
- **SBERT semantic similarity:** Uses sentence embeddings and cosine similarity to measure semantic alignment between generated and reference answers.

> **Results note:** The dissertation's discussion describes DeepSeek as achieving the highest SBERT score, but the values transcribed from its Table 4(b) show TinyLlama at 0.7069 and DeepSeek at 0.6266. The table values are reproduced here as reported; this discrepancy should be checked against the original evaluation outputs before drawing a definitive ranking from SBERT.

### Training and validation loss

The dissertation includes loss curves for DeepSeek with 7-layer and 4-layer LoRA configurations, TinyLlama with 4-layer LoRA, and GPT-Neo with 4-layer LoRA.

## Key Findings

- **LoRA enabled fine-tuning under constrained GPU memory** by reducing the number of trainable parameters compared with updating all model weights.
- **DeepSeek-R1-Distill-Qwen-1.5B produced the strongest overall answer quality in the dissertation's qualitative conclusion**, with an acceptable training-time and GPU-resource trade-off.
- **TinyLlama used the least GPU resources and training time** in the reported comparison, making it a lightweight alternative; its shorter responses involved trade-offs in lexical precision.
- **GPT-Neo required more training time to reach the same epoch count** and showed less stable loss behaviour. It was therefore evaluated for 0.25 epochs rather than 0.5.
- Applying LoRA to more layers increased the number of trainable parameters and the associated training and memory overhead.
- Stratified sampling mattered: the dissertation reports that models trained without stratification struggled to answer questions from AWS services excluded from the training set.

## Deployment Feasibility

The research investigated local and cloud deployment options. An attempt to deploy the trained model on the free Hugging Face Spaces tier encountered an insufficient-memory error.

The dissertation concludes that the tested models exceeded the available local deployment resources and identifies GPU-backed cloud infrastructure, with the model packaged in a container and exposed through an API endpoint, as a potential deployment approach.

Potential applications include:

- AWS customer-support assistance.
- Answering questions from an organisation's internal knowledge base.
- Supporting employee onboarding and knowledge transfer.
- Escalating questions to a human agent when the chatbot cannot provide a reliable answer.

## Limitations

- Google Colab session and resource availability can affect compute measurements.
- Standard text-generation metrics do not always align with human evaluation.
- The evaluation was limited to English-language tasks.
- GPT-Neo was trained for fewer epochs than the other models, which limits direct comparison of training outcomes.

## Future Work

1. **QLoRA and quantisation:** Explore 4-bit quantisation, Double Quantization and paged optimisers to reduce memory usage.
2. **Domain-Adaptive Pretraining (DAPT):** Introduce AWS-domain pretraining before LoRA fine-tuning to improve domain vocabulary and contextual understanding.
3. **Real-world deployment:** Evaluate a DeepSeek-powered assistant in a small-business environment over a longer period, measuring usability, cost and adaptability.

## Research Contribution

This study compares the trade-offs between model quality, training time and compute requirements when adapting lightweight open-weight LLMs to a specialised domain. It demonstrates a practical fine-tuning workflow using instruction-formatted data and LoRA, and examines the infrastructure considerations involved in moving from experimentation to deployment.

---

**Author:** Mitali Utekar  
**Research area:** Artificial Intelligence · Large Language Models · NLP · Transfer Learning · PEFT · LoRA · Model Evaluation  
**Project:** MSc Artificial Intelligence Dissertation
