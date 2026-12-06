# Expected Model Performance

**Primary evaluation metric:** Test accuracy

### Model 1: Randomly Initialized BERT-base

**Expected best test accuracy: 55%**

I expect this model to perform only slightly above random guessing, since it must learn language representations and abductive reasoning from the relatively small training dataset without pretrained knowledge.

### Model 2: Pretrained BERT-base + Multiple-Choice Classifier

**Expected best test accuracy: 65%**

I expect pretrained BERT to outperform the randomly initialized model by leveraging its contextual language representations. Bhagavatula et al. (2020) achieved approximately 69% accuracy with fine-tuned BERT-large. 

### Model 3: Apertus-8B-Instruct (Prompt Engineering)

**Expected best test accuracy: 75%**

I expect Apertus to achieve the highest accuracy due to its significantly larger parameter count (8B vs 110M), extensive pretraining, and reasoning capabilities. With carefully designed prompts, I expect it to outperform both BERT models without task-specific fine-tuning.

### Reference

Bhagavatula et al. (2020), *Abductive Commonsense Reasoning*. The original ART benchmark reports up to 68.9% accuracy for fine-tuned BERT-large. These results provide a reference, although the course dataset and model configurations differ.