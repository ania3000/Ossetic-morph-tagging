# Ossetic Morphological Analysis

A repository for Ossetic morphological tagging (in classic and multi-task modes) using BERT fine-tuning.

## Overview

This repository provides models and code for morphological analysis for Iron Ossetic. 

| Resource | Description | Link |
| :--- | :--- | :--- |
| **Pre-trained LM** | Google's multilingual BERT fine-tuned on Ossetic data. | [HuggingFace](https://huggingface.co/AlexeySorokin/ossbert-onc-unlab-from_multilingual-bs64-5epochs) |
| **Tagger** | Fine-tuned model for POS and features prediction in classic mode. | [HuggingFace](https://huggingface.co/ossetic-encoders/ossbert-morph-v2) |
| **Dataset** | Morphologically annotated dataset adhering to UD schema (5454 sentences). | [GitHub](https://github.com/ania3000/Ossetic-COT) |
| **Paper** | Research paper describing methodology and experimental results. | [arXiv](https://arxiv.org/abs/2607.04895) and [this repository](https://github.com/ania3000/Ossetic-morph-tagging/blob/main/papers/Ossetic-morph-tagging-paper.pdf)|
| **Slides**| Slides from the conference "Dialogue" | [This repository](https://github.com/ania3000/Ossetic-morph-tagging/blob/main/papers/Ossetic-morph-tagging-slides.pdf) |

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
To be continued...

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

