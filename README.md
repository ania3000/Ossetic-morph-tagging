# Ossetic Morphological Analysis

A repository for Ossetic morphological tagging (in classic and multi-task modes) using BERT fine-tuning. Related to [the paper](https://arxiv.org/abs/2607.04895).

[![ArXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2607.04895)
[![Tagger (Classic)](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Tagger-blue)](https://huggingface.co/ossetic-encoders/ossbert-morph) 
[![Dataset](https://img.shields.io/badge/GitHub-Ossetic--COT%20Dataset-green)](https://github.com/ania3000/Ossetic-COT)

## Overview

This repository provides models and code for morphological analysis (tagging and lemmatization) for Iron Ossetic. 

| Resource | Description | Link |
| :--- | :--- | :--- |
| **Pre-trained LM** | Google's multilingual BERT fine-tuned on Ossetic data. | [HuggingFace](https://huggingface.co/AlexeySorokin/ossbert-onc-unlab-from_multilingual-bs64-5epochs) |
| **Tagger** | Fine-tuned model for POS and features prediction in classic mode. | [HuggingFace](https://huggingface.co/ossetic-encoders/ossbert-morph-v2) |
| **Dataset** | Morphologically annotated dataset adhering to UD schema (5454 sentences). | [GitHub](https://github.com/ania3000/Ossetic-COT) |
| **Paper** | Research paper describing methodology and experimental results. | [arXiv](https://arxiv.org/abs/2607.04895) |

### Demo HF Spaces

| Task | Description | Link |
| :--- | :--- | :--- |
|**MLM demo**| Filling masks in sentences in Ossetic. |[HF Spaces](https://huggingface.co/spaces/ania3000/ossetic-mlm) |

To be continued...

## Installation

```bash
git clone https://github.com/ania3000/Ossetic-morph-tagging.git
cd Ossetic-morph-tagging
```
If you are using Google Colab cmd:
```bash
bash setup_environment.sh
```
Else:
```bash
setup_environment.sh
```

### Training and evaluation
Training data is located at data/ after execution of setup_environment.sh.
For tagging in multi-task mode change the 'mode' argument value in the code below to multitask.
   
```bash
huggingface-cli login
python train.py \
    --mode classic \
    --model_checkpoint AlexeySorokin/ossbert-onc-unlab-from_multilingual-bs64-5epochs \
    --train_path data/train.conllu \
    --dev_path data/dev.conllu \
    --test_path data/test.conllu \
    --epochs 25 \
    --push_to_hub \
    --hub_model_id user-name/model-name
```
### Inference
For inference of a fine-tuned model on a single sentence pass 'text' argument:
```bash
python predict.py --text "Райсом нæм бацæуинæгтæ æрбацæудзысты."
```
For inference on a txt-file pass 'input_file' argument:
```bash
python predict.py --input_file data_sample.txt --output_file parsed_output.conllu
```

## Metrics
Evaluation metrics obtained on Ossetic-COT test set:

|| Accuracy | Sentence Accuracy |
| :--- | :--- | :--- |
| **Tagger (classic mode)** | 95.60 | 61.54 |

## Citation
```
@inproceedings{shatskikh2026ossetic,
  title={Ossetic-COT: Designing a morphologically annotated corpus and morphological analyzer for Ossetic},
  author={Shatskikh, Anna and Sorokin, Alexey},
  booktitle={Komp'juternaja Lingvistika i Intellektual'nye Tehnologii},
  year={2026},
  pages={544-555}
}
```

