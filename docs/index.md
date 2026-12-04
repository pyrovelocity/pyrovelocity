# Documentation

`pyrovelocity` is a Bayesian, generative, and multivariate RNA velocity
model to estimate _uncertainty_ in predictions of future cell states from
minimal models approximating splicing dynamics.
This approach models _raw sequencing counts_ with _synchronized cell time_ across
all expressed genes to provide quantifiable information on
cell fate choice and developmental trajectory dynamics.

## Features

- Probabilistic modeling of RNA velocity
- Direct modeling of raw spliced and unspliced read counts
- Diagnostic analyses and visualizations of model uncertainty
- Synchronized cell time estimation across genes
- Multivariate modeling of gene expression and velocity prediction

![Velocity workflow comparison](source/readme_figure1.png)

```{toctree}
---
hidden: true
maxdepth: 3
titlesonly: true
---

readme.md
installation.md
tutorials.md
api/index.md
contributing.md
authors.md
history.md
GitHub <https://github.com/pyrovelocity/pyrovelocity>
```

# Indices and tables

- {ref}`genindex`
- {ref}`modindex`
