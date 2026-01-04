# Intent Classification and OOS Detection

NLP project focused on intent classification and out-of-scope (OOS) detection using the OOS-eval small dataset.

## Context
This project addresses intent classification in task-oriented dialogue systems, with a particular focus on reliably detecting out-of-scope queries.  
The goal is to reject unsupported user inputs while maintaining strong performance on in-scope intent prediction.

## Approach
The proposed pipeline combines:
- Sentence embeddings for semantic representation of user queries,
- A supervised intent classifier trained on in-scope examples,
- A dedicated binary classifier for OOS detection based on uncertainty-related features extracted from the intent classifier.

The overall inference workflow is illustrated below.

![Inference pipeline](images/pipeline_ML.png)


## Results
Compared to treating OOS as an additional intent class, the proposed approach achieves significantly higher OOS recall.  

## Demo API
A lightweight inference API was implemented to allow interactive testing of the pipeline.  
The demo is deployed as a Hugging Face Space and enables real-time intent prediction and OOS detection on custom inputs.

🔗 Live demo: https://huggingface.co/spaces/MathysG/intent-classifier

## Documentation
A detailed technical report describing the dataset, methodology, experiments, and error analysis is available here:

📄 [Technical report](REPORT.md)

Model training and evaluation are implemented in the main notebook : 

📓 [Notebook](notebooks/intent_classification_oss.ipynb)
