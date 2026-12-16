# A public article and its propagation graph

FakeNewsNet article `politifact128`, **2007 Federal Tax Rate Schedules**, has a corresponding cascade in the public Hierarchical Propagation Networks dataset. This excerpt is from the schedules published by the IRS.

> Schedule X—If your filing status is Single

The English government text illustrates the article input. The Persian experiment uses the datasets and evaluation described in the main README. [IRS source, page 13](https://www.irs.gov/pub/irs-prior/i1040tt--2007.pdf#page=13) · [Archived article URL listed in FakeNewsNet](https://web.archive.org/web/20061206054712/http://www.irs.gov:80/formspubs/article/0,,id=164272,00.html)

![Real public propagation graph with a relabeled article and social posts](public-politifact128-cascade.png)

The graph retains the parent–child structure from `politifact_real/politifact128.json` in the upstream `nx_network_data.zip`. The article is labeled `story` and the social nodes are numbered in the graph. Orange nodes are posts with descendants. The bundled JSON contains the projected edges.

| Measure | Value |
| --- | ---: |
| Nodes, including the article root | 29 |
| Social posts | 28 |
| Parent–child edges | 28 |
| Maximum depth | 3 |
| Maximum width | 23 |
| Leaves | 25 |

```bash
python examples/summarize_cascade.py examples/public-politifact128-cascade.json
```

The text branch receives normalized text and additional article features. The graph projection supplies structural values such as depth and width. The original graph model also used timing. The output shown here is a set of structural statistics for the public example.

[FakeNewsNet headline index](https://github.com/KaiDMML/FakeNewsNet/blob/master/dataset/politifact_real.csv) · [Upstream propagation graphs and citation](https://github.com/mdepak/fake-news-propagation) · [Bundled graph projection](../examples/public-politifact128-cascade.json)
