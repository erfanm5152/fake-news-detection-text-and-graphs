# Fake News Detection with Text and Propagation Graphs

Bachelor's capstone in Computer Engineering at Amirkabir University of Technology. The project classifies Persian news as real or fake using two sources of evidence. The text branch models the article and its linguistic features. The propagation branch models how replies and reposts spread. A late-fusion model learns from both branches' class scores.

## Architecture

![Architecture showing the ParsBERT article branch and the structural and temporal propagation branch feeding four class scores into a fusion network](docs/architecture.png)

1. **Text.** Normalize Persian text and encode it with ParsBERT. Project the text representation to 256 dimensions, append topic, sentiment, named-entity and readability features, then estimate scores for the real and fake classes.
2. **Propagation.** Build directed cascades from repost and reply events. Extract structural and temporal features such as depth, branching and time delays, scale the feature vectors, then classify them with the graph-feature network.
3. **Fusion.** Concatenate the real and fake scores from each branch. The recorded fusion model maps those four values through a ten-unit hidden layer to two output scores.

The [editable architecture diagram](docs/architecture.md) describes the same interfaces. The [fusion notebook](notebooks/05-model-fusion.ipynb) shows how the feature tables, saved models and scores are joined.

## Run the examples

Python 3.10 or later is enough for these examples. Both cascades are synthetic and have seven posts.

```bash
python examples/summarize_cascade.py
python examples/summarize_cascade.py examples/chain.json
```

![Two example cascades with the same number of nodes. The branching example has depth 3, width 3 and 3 leaves. The chain has depth 6, width 1 and 1 leaf.](docs/example-cascades.png)

| Input | Posts | Maximum depth | Maximum width | Leaves |
| --- | ---: | ---: | ---: | ---: |
| [Branching cascade](examples/cascade.json) | 7 | 3 | 3 | 3 |
| [Linear cascade](examples/chain.json) | 7 | 6 | 1 | 1 |

Depth counts edges from the root and width counts the most posts at any single depth. The JSON inputs contain a root ID and directed parent–child pairs. The demo prints these shape statistics and runs without training data or checkpoints.

### Work through the structural features

The demonstration starts a breadth-first traversal at the root. Each directed parent–child edge adds one to the next post's depth. Grouping visited nodes by depth gives the shape of a cascade independent of its total post count.

| Distance from the root | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Branching example | 1 | 2 | 3 | 1 | 0 | 0 | 0 |
| Chain example | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

For the branching example, the widest level is depth 2 with three posts. Its leaves are `post-3`, `post-4`, and `post-6`, each with no outgoing edge. For the chain, every level has width 1 and only the final post is a leaf. These structural measurements demonstrate the input representation. The trained graph branch also uses timing and emits a separate pair of class scores. [Example traversal](examples/summarize_cascade.py)

## Real example from a public corpus

FakeNewsNet lists **2007 Federal Tax Rate Schedules** as article `politifact128`. The source document includes the line “Schedule X—If your filing status is Single.” The paired public propagation tree has 29 nodes including the article root and reaches depth 3. Node labels in the figure are local to the illustration. [Walkthrough, sources and reproduction command](docs/public-example.md)

![Relabeled propagation graph for the actual FakeNewsNet article politifact128](docs/public-politifact128-cascade.png)

## Recorded results

The original fusion notebook reports the following results on the same 45-item evaluation sample, with 28 real and 17 fake items. These are aggregate values from its saved classification reports. The [metrics CSV](docs/recorded-evaluation.csv) contains the values plotted below.

![Grouped bar chart comparing accuracy, macro F1 and fake-class recall for the text, graph and fusion models](docs/recorded-evaluation.png)

| Model | Accuracy | Macro F1 | Fake-class precision | Fake-class recall |
| --- | ---: | ---: | ---: | ---: |
| ParsBERT and article features | 67% | 0.66 | 0.55 | 0.71 |
| Propagation-graph classifier | 73% | 0.71 | 0.67 | 0.59 |
| Text and graph fusion | 71% | 0.71 | 0.59 | 0.76 |

## Conclusion

The propagation model was the most accurate on this sample, correctly classifying 33 of 45 items. Fusion correctly classified 32 of 45, tied the propagation model on macro F1 at the reported precision, and detected 13 of 17 fake items compared with 10 for the propagation model. Fusion also labeled more real items as fake, as reflected in its lower fake-class precision. A single 45-item sample supports this comparison and leaves generalization to other samples open.

## Notebooks and data

| Stage | Notebook | Purpose |
| --- | --- | --- |
| Build cascades | [01 · Propagation graphs](notebooks/01-propagation-graphs.ipynb) | Construct separate reply and repost trees and inspect their structure |
| Build article features | [02 · Feature engineering](notebooks/02-feature-engineering.ipynb) | Calculate sentiment, readability and named-entity features |
| Train and evaluate the text branch | [03 · Text classifier](notebooks/03-text-classifier.ipynb) | Compare ParsBERT variants with different feature combinations |
| Train and evaluate the graph branch | [04 · Graph classifiers](notebooks/04-graph-classifiers.ipynb) | Compare classifiers on cascade features |
| Combine predictions | [05 · Model fusion](notebooks/05-model-fusion.ipynb) | Join model scores, train the fusion classifier and evaluate all three variants |
| Build the topic feature | [Supporting notebook · News categorization](notebooks/support-news-categorization.ipynb) | Train the auxiliary category model |

The repository includes the research code, runnable synthetic examples and aggregate results. The Taj dataset is confidential, including Taj records in combined datasets and derived row-level exports. The historical experiment requires the corresponding local training and evaluation tables, model checkpoints and the graph feature scaler. The notebooks retain the expected filenames for those inputs. For the original `PackDataset` imports, add [`src/`](src/) to the notebook's Python module path. The [requirements file](requirements.txt) lists the main research dependencies.

## Dataset sources

| Input | Role and source |
| --- | --- |
| FakeNewsNet, PolitiFact and GossipCop | Public labeled news sources underlying the graph experiments. The publisher's repository describes the collections and data-access workflow. [FakeNewsNet dataset](https://github.com/KaiDMML/FakeNewsNet) |
| Hierarchical Propagation Networks | The graph-training notebook loads the PolitiFact and GossipCop NetworkX graphs from the upstream `data/nx_network_data` layout. [Graph data and code](https://github.com/mdepak/fake-news-propagation) · [ICWSM methods paper](https://arxiv.org/abs/1903.09196) |
| Public worked example | The [annotated PolitiFact example](docs/public-example.md) links the original article and its public propagation tree. |
| Taj research collection | Used for the private Persian evaluation. The Taj corpus and its row-level derivatives are confidential. The repository provides synthetic examples and aggregate evaluation figures. |

## License

The [MIT License](LICENSE) applies only to these two original code files.

- [`src/PackDataset.py`](src/PackDataset.py)
- [`examples/summarize_cascade.py`](examples/summarize_cascade.py)

The license grant excludes all other files, including upstream-derived code, notebooks, documentation, figures, sample cascades, and data. The [public worked example](docs/public-example.md) documents the provenance of the example cascade.

## Primary references

The graph branch follows the propagation networks in [1] for reply and repost cascades and their structural and temporal features. The text branch uses ParsBERT [2] as the pretrained encoder for Persian articles. The graph experiments use the public PolitiFact and GossipCop collections documented in [3].

The capstone's late-fusion classifier is the project's own design. It combines the two class scores from each branch.

[1] K. Shu, D. Mahudeswaran, S. Wang, and H. Liu, “Hierarchical propagation networks for fake news detection: Investigation and exploitation,” in *Proc. Int. AAAI Conf. Web Soc. Media*, vol. 14, no. 1, 2020, pp. 626–637, doi: [10.1609/icwsm.v14i1.7329](https://doi.org/10.1609/icwsm.v14i1.7329).

[2] M. Farahani, M. Gharachorloo, M. Farahani, and M. Manthouri, “ParsBERT: Transformer-based model for Persian language understanding,” *Neural Process. Lett.*, vol. 53, no. 6, pp. 3831–3847, 2021, doi: [10.1007/s11063-021-10528-4](https://link.springer.com/article/10.1007/s11063-021-10528-4).

[3] K. Shu, D. Mahudeswaran, S. Wang, D. Lee, and H. Liu, “FakeNewsNet: A data repository with news content, social context, and spatiotemporal information for studying fake news on social media,” *Big Data*, vol. 8, no. 3, pp. 171–188, 2020, doi: [10.1089/big.2020.0062](https://doi.org/10.1089/big.2020.0062).
