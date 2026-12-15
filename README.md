# Fake News Detection with Text and Propagation Graphs

Bachelor's capstone project in Computer Engineering at Amirkabir University of Technology. The research code compares text-based classification with structural and temporal features from repost and reply trees, then combines their predictions.

| Stage | Notebook |
| --- | --- |
| Propagation tree construction | [01](notebooks/01-propagation-graphs.ipynb) |
| Feature engineering | [02](notebooks/02-feature-engineering.ipynb) |
| Text classifier | [03](notebooks/03-text-classifier.ipynb) |
| Graph classifiers | [04](notebooks/04-graph-classifiers.ipynb) |
| Combination of model predictions | [05](notebooks/05-model-fusion.ipynb) |

## Recorded evaluation

The saved [fusion notebook](notebooks/05-model-fusion.ipynb) reports accuracy and macro F1 on a 45-item evaluation sample. Its text branch combines a BERT representation with article features. The fusion model takes the class scores from the text and graph branches as input.

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| BERT with auxiliary article features | 67% | 0.66 |
| Propagation-graph classifier | 73% | 0.71 |
| Text and graph fusion | 71% | 0.71 |

On this sample the graph classifier had the highest accuracy, and the graph and fusion classifiers had the same macro F1 at the reported precision. The values are from the original recorded classification reports.

## Synthetic propagation example

The training workflow uses separate datasets and checkpoints. To inspect tree features without training a model, use the synthetic example, which has seven posts, depth three, width three, and three leaves.

```powershell
python examples/summarize_cascade.py
```

```mermaid
flowchart LR
    A[Article text] --> B[Text classifier]
    C[Repost and reply events] --> D[Propagation trees and graph features]
    D --> E[Graph classifier]
    B --> F[Prediction fusion]
    E --> F
```
