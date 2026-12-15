# Architecture

```mermaid
flowchart LR
    accTitle: Text and Propagation Fusion
    accDescr: A ParsBERT model and a propagation feature network each estimate two class scores. A fusion network combines all four values into the final scores.
    article["Persian article"] --> article_features["ParsBERT and article features"]
    article_features --> text_scores["Two text scores"]
    events["Reply and repost events"] --> graph_features["Directed cascades and timed features"]
    graph_features --> graph_scores["Two graph scores"]
    text_scores --> fusion["Four inputs → ten hidden units"]
    graph_scores --> fusion
    fusion --> prediction["Real and fake scores"]
    classDef input fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef model fill:#f0fdfa,stroke:#0f766e,color:#134e4a
    classDef output fill:#fff7ed,stroke:#c2410c,color:#7c2d12
    class article,events input
    class article_features,graph_features,fusion model
    class prediction output
```
