# Intent Classification Using OOS-eval Small Dataset

## 1. Task Overview

We address the problem of **intent classification** and **out-of-scope (OOS) detection** in task-oriented dialogue systems, using the **OOS-eval small** dataset.

Traditional intent classification assumes that every user query belongs to one of the known intent classes. However, in real-world applications, users may submit inputs that fall **outside the system’s supported capabilities**. Detecting such **OOS queries** is essential for building robust and user-friendly assistants that can reject unsupported requests.

Our goal is to build a system that can:
- Accurately **classify the user’s intent** when it falls within the supported scope,
- Reliably **detect and reject OOS queries** that do not match any known intent.

The **OOS-eval small** dataset covers **150 intent classes** across various domains and includes dedicated **out-of-scope examples**. It is split into three subsets:
- **Training set**: 7,600 samples (50 per intent + 100 OOS),
- **Validation set**: 3,100 samples (20 per intent + 100 OOS),
- **Test set**: 5,500 samples (30 per intent + 1,000 OOS).

To illustrate the nature of the data, the following table shows a few example queries along with their associated labels:


| Query                                                | Label                |
|:-----------------------------------------------------|:---------------------|
| how do you say good bye in french                    | translate            |
| i'd like you to add oranges to my shopping list      | shopping_list_update |
| what are popular mountains to hike in arizona        | travel_suggestion    |
| a show on broadway                                   | OOS                  |
| can i mix antifreeze with water                      | OOS                  |

## 2. Approach

### 2.1 Pipeline Options

Several strategies are commonly used for OOS detection [^1]:
- Treating OOS as an **additional intent class**,  
- Applying **thresholding** on a confidence score (e.g., **Maximum Softmax Probability**),  
- Using a **separate binary classifier** to detect OOS examples.

After experimentation (excluding the threshold-based rejection approach), we retained the **binary classifier approach**, as it provided better **OOS recall** and **overall accuracy** compared to treating OOS as a 151st intent class.

Below is a schematic view of the final inference pipeline:

![Pipeline](images/pipeline_ML.png)

---

[^1]: Stefan Larson, Anish Mahendran, Joseph J. Peper, Christopher Clarke, Andrew Lee, Parker Hill, Jonathan K. Kummerfeld, Kevin Leach, Michael A. Laurenzano, Lingjia Tang, Jason Mars. *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, Clinc, Inc., Ann Arbor, MI, USA.


### 2.2 Components

#### 2.2.0 Data Splitting Strategy

To ensure that both the intent classifier and the OOS detector are trained properly and independently, we split the original training set into two distinct parts:

- **90% of the in-scope training examples** are used to train the intent classifier.
- The remaining **10% of in-scope examples**, along with **all available OOS training examples**, are used to train the binary OOS classifier.

Given that the dataset contains only 100 OOS training examples, we decided to keep the majority of the in-scope data for training the intent classifier, and to reserve only 10% of the in-scope examples for training the OOS detector.  
This choice helps avoid excessive imbalance in the binary OOS classification task while preserving strong performance for intent classification.

#### 2.2.1 Embedding System

We initially experimented with simpler text representation techniques such as **TF-IDF vectorization**. However, these methods led to relatively poor classification results and are quite limited in terms of generalization, as their vocabulary is restricted to the training data.

To address this, we turned to **sentence embedding models** that provide dense and semantically meaningful vector representations. Since our input sentences are **short**, in **English**, and we aimed for a **lightweight and efficient model**, we shortlisted a few options:

- `all-MiniLM-L6-v2` 
- `intfloat/e5-small-v2`
- `nli-distilroberta-base-v2`


Among these, we selected `intfloat/e5-small-v2` as our final embedding system, as it yielded higher accuracy on in-scope intent classification during preliminary experiments.

#### 2.2.2 Intent Classifier

We evaluated several classical classifiers for the intent prediction task, including Support Vector Machines (SVM), Logistic Regression (LR), and a simple Multi-Layer Perceptron (MLP). While all models achieved solid performance on the validation set (with accuracy exceeding 90%), the MLP outperformed the others, reaching 95.6% accuracy.

In addition, we discarded the SVM-based approach because our pipeline required the classifier to **output meaningful probability distributions**, which is not natively supported by standard SVMs.

We trained the MLP using only **in-scope examples**, and selected the final model by retaining the checkpoint with the **lowest validation loss** (cross-entropy).


#### 2.2.3 Uncertainty Features + OOS Classifier

To detect OOS (Out-Of-Scope) examples, we extract a set of **uncertainty-related features** from the output of the intent classifier. After experimenting with various candidates, we retained the following three features:

- **Entropy of the softmax distribution**: captures the overall uncertainty of the model by measuring how spread out the predicted probabilities are across all classes. It is computed as  
  $$
  H(\mathbf{p}) = -\sum_{i=1}^{K} p_i \log p_i
  $$  
  where $\mathbf{p}$ is the softmax probability vector over the $K=150$ classes.

- **Maximum Softmax Probability (MSP)**: directly reflects the model’s confidence in its top prediction. It is defined as  
  $$
  \max_i p_i
  $$

- **Euclidean distance to the class centroid**: for each intent class, we precompute a **centroid vector** by averaging all training sentence embeddings belonging to that class. At inference time, we compute the **Euclidean distance between the input embedding $\mathbf{z}$ and the centroid $\mathbf{c}_{\hat{y}}$ of the predicted class $\hat{y}$**:  
  $$
  \|\mathbf{z} - \mathbf{c}_{\hat{y}}\|_2
  $$  
  This provides a measure of how typical or atypical the input is with respect to the class it was assigned to.

These features are then used to train a **binary classifier** to distinguish between **in-scope (INS)** and **out-of-scope (OOS)** inputs. After a quick comparison of several models, we selected **Logistic Regression** for its simplicity and efficiency.

Given the nature of the OOS detection task in chatbot systems, we identified **OOS recall** as a critical performance metric — more important than precision. In practice, it's usually safer to say "I don't know" than to give a wrong answer.

To promote high OOS recall, we implemented two key strategies:

- We trained the model with `class_weight="balanced"` to compensate for the **class imbalance** in our dataset, where OOS examples were significantly underrepresented.
- After training, we applied a **custom threshold** on the predicted OOS probability (i.e., the model’s probability output for the OOS class). This threshold was **tuned on the validation set** to achieve a satisfactory OOS recall — typically targeting $\text{Recall}_{\text{OOS}} \geq 95\%$.


---

## 3. Evaluation

### 3.1 Results

The table below summarizes the performance of our final model on the test set, using key metrics : 

| Model           | In-scope Accuracy | OOS Recall | OOS Precision | Global Accuracy |
|----------------|-------------------|------------|----------------|------------------|
| Model oos-binary| 0.8960            | 0.9120     | 0.7367         | 0.8989           |
| Model oos-train | 0.9442            | 0.4370     | 0.9754         | 0.8520           |


Our model (oos-binary) achieves a good overall accuracy and performs well on in-scope intent classification (89.6%).
The high OOS recall (91.2%) shows that it correctly detects most out-of-scope queries.
As expected, the OOS precision is lower, since we prioritized recall to reduce the risk of missing OOS inputs.

For comparison, we also evaluated a model trained by treating OOS as a 151st intent class (Model oos-train).
This model shares the same architecture as our in-scope intent classifier. 
We observe that it achieves better accuracy on in-scope examples (94.4%), but its OOS recall drops significantly (43.7%), meaning it fails to detect more than half of the out-of-scope queries.
This highlights the advantage of using a dedicated OOS detector when recall is a priority.

### 3.2 Error Analysis

Among the 548 total errors made by the model on the test set, we identified three main types:

- **False Acceptances** (88/556): OOS queries wrongly classified as in-scope.

  Examples:
  - Query: *give me the weather forecast for today*  
    True label: oos  Predicted: weather  
  - Query: *what is global warming*  
    True label: oos  Predicted: weather  

 These errors often occur when the query shares strong lexical similarities with existing in-scope intents. In some cases, the labeling itself may be questionable, suggesting inconsistencies in the dataset (as illustrated by the weather example).
 
 
 
- **False Rejections** (326/556): In-scope queries wrongly rejected as OOS.

  Examples:
  - Query: *how might I say hello if I were Scottish*  
    True label: translate  Predicted: oos  
  - Query: *hush*  
    True label: cancel  Predicted: oos  

The model sometimes misclassifies queries and completely misses the correct intent (e.g. the translate example). This is mainly due to our conservative strategy that favors high OOS recall. In other cases, the input is genuinely hard to interpret, and again, our approach tends to reject such queries as OOS rather than risk a wrong classification.



- **Intent Confusions** (142/556): In-scope queries predicted with the wrong intent.

  Examples:
  - Query: *can you speak quieter*  
    True label: change_volume  Predicted: whisper_mode  
  - Query: *is my visa bill over my limit this month*  
    True label: transactions  Predicted: credit_limit  

These errors usually happen when intents are semantically close, making it difficult for the model to clearly distinguish between them.
  
---

## 4. Key Findings & Challenges

- **OOS Detection Strategy**  
  Treating OOS (out-of-scope) detection as a binary classification task—rather than as a regular intent class—proved more effective. Since OOS queries do not belong to any predefined intent category, their distribution in the embedding space is highly variable and unpredictable, a dedicated binary detector based on model *uncertainty*  offers better recall and robustness than simply adding OOS as a 151st intent.

- **Feature Engineering for the OOS Detector**  
  Using only the intent classifier’s output (e.g., max softmax, entropy) already yielded good results. However, adding embedding-based features—such as the distance to the nearest in-scope centroid—led to improvements in performance.

- **Dataset Quality & Imbalance**  
  Some test examples appear to be misclassified or ambiguous, suggesting the dataset could benefit from additional cleaning. Moreover, OOS examples are underrepresented, which limits training effectiveness. Exploring data augmentation strategies for OOS could help mitigate this issue.

- **Time Limitations & Future Directions**  
  Due to time constraints, we were not able to test other promising approaches. These include threshold-based methods, entropy-regularized loss functions (to encourage high uncertainty for OOS inputs), and alternative scoring techniques. A deeper dive into recent literature could uncover additional methods to further improve OOS detection.

---


## 5. Instructions to Run the Code

This repository contains a Jupyter notebook implementing an **intent classification and out-of-scope (OOS) detection pipeline** using the `OOS-eval small` dataset.

### Prerequisites

Make sure you have the following Python packages installed:

```bash
pip install numpy pandas scikit-learn torch pytorch-lightning sentence-transformers matplotlib
```


### Dataset 

The file data_small.json (from the OOS-eval dataset) is already included in the repository. No extra download is required.

###  How to Run

Open the notebook (`.ipynb` file) using Jupyter and run all cells from top to bottom.

**Note:** The notebook was developed and tested on Kaggle (which offers a lot of RAM).  


###  Example Usage

At the end of the notebook, you can test your own queries using:

```python
model.predict("can you play some jazz music?")
```

### Model Saving and Inference Module

To facilitate reuse and testing, I saved all trained components of the pipeline the folder "model":

- The PyTorch Lightning intent classifier (`intent_classifier.ckpt`)
- The scikit-learn OOS detector pipeline (`oos_detector.pkl`)
- The fitted label encoder and class centroids (`label_encoder.pkl`, `class_centroids.pkl`)
- The optimal threshold for OOS detection (`oos_threshold.pkl`)

An additional script (`inference.py`) is provided for standalone inference using these saved components.