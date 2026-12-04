# Graph Neural Networks for Ocean Forecasting: Predicting Sea Surface Temperature Anomalies and Marine Heatwave Precursors

![Python](https://img.shields.io/badge/Python-3.13.16-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?logo=pytorch&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch_Geometric-2.8.1-3C2179)
![Xarray](https://img.shields.io/badge/Xarray-2025.12.0-336699)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## Abstract
The variability of sea surface temperature is one of the most consequential signals in the climate system: it shapes weather patterns, drives ENSO, and produces marine heatwaves (MHWs), prolonged extreme warm events that devastate marine ecosystems and the industries that depend on them.

Most deep learning approaches to SST forecasting treat the ocean as an image and apply convolutional architectures. But the ocean is not an image: distant regions are physically and statistically coupled through teleconnections: an anomaly in the equatorial Pacific is linked to conditions off Australia, in the Indian Ocean, and beyond. A graph structure allows us to incorporate those long-range dependencies directly into the model.

In this tutorial we build that idea end-to-end: convert a global gridded SST product into a graph whose edges encode teleconnections, train a GraphSAGE model for 1-month-ahead global SSTA forecasts, evaluate it against persistence and climatology baselines, map where the GNN adds skill (including known MHW hotspots), and extend forecasts to longer leads recursively. Throughout, we work with the paper's published artifacts: archived forecasts, model checkpoints, and code. Therefore, users can compare their results against the published forecasts.
### Authors

- Varvara Vetrova — Australian Catholic University
- Ding Ning — University of Canterbury
- Karin R. Bryan — University of Auckland
- Yun Sing Koh — University of Auckland

Accepted for poster presentation at the NeurIPS 2026 Climate Change AI workshop, *Tackling Climate Change with Machine Learning* (Tutorials Track, submission 3).

## Learning Objectives
After completing this tutorial, participants should be able to:
1. **Explain why graphs suit ocean data:** what teleconnections are, and why correlation-based edges capture structure that local convolution cannot.
2. **Construct a graph from a gridded climate dataset:** nodes from ocean grid cells, edges from Pearson correlation on training data, without temporal leakage.
3. **Train a GraphSAGE model** for 1-month-ahead global SSTA forecasting with PyTorch Geometric.
4. **Evaluate forecasts against suitable baselines:** persistence and climatology, produce per-node skill maps rather than a single global score.
5. **Produce recursive multi-step forecasts** and interpret how skill decays with lead time.
6. **Recognize the extremes problem:** why MSE-trained models under-predict the large anomalies most relevant to marine heatwaves, and what research directions address it.
  
### Intended Audience
This tutorial is designed for researchers, practitioners, and students working at the intersection of climate science and machine learning. Specifically:
- **Ocean and climate scientists** who may not have a machine learning background but want hands-on experience applying GNNs to familiar datasets. GNN concepts are introduced through familiar ideas, such as correlation maps and teleconnection analysis, rather than assuming prior knowledge.
- **Machine learning researchers and data scientists** looking to explore a scientific application involving open data, baseline comparisons, and open research problems.
- **Graduate students and early-career researchers** interested in developing an end-to-end, reproducible pipeline, from raw NetCDF data to spatial maps of forecasting skill, which they can extend to their own research projects.

### Prerequisites

Participants should be familiar with:

- **Basic Python programming**, including NumPy arrays, functions, and plotting with Matplotlib.
- **Jupyter or Google Colab notebooks** for running and modifying Python code.
- **Fundamentals of supervised machine learning**, including model training, loss functions, and evaluation on held-out data.

No prior experience with graph neural networks (GNNs) is required.


### Tutorial walkthrough video

 
➡️ [**Watch the tutorial walkthrough**](https://drive.google.com/file/d/1G1X0U2cEMx3QxkPHnzP_3TW3xoawHZe3/view)


---
## Repository Contents

| Resource | Description |
|----------|-------------|
| [Tutorial notebook](notebook/gnn_sst_forecasting_tutorial_fixed.ipynb) | Jupyter notebook covering graph construction, GraphSAGE-based SSTA forecasting, baseline comparisons, and forecast evaluation. |
| [Model card](model-card/model_card.md) | Documentation of the GraphSAGE model, including its architecture, evaluation, and limitations. |
| [Emissions reporting](emissions-reporting/CARBON_EMISSIONS.md) | Documentation of computational resources, energy consumption, and carbon emissions. |


---


## Software Requirements

The reference Colab environment observed on 4 December 2026 successfully completed imports and version reporting on CUDA. Direct dependencies are pinned in [requirements.txt](requirements.txt).

| Software | Reference version |
|---|---|
| Python | 3.13.16 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| xarray | 2025.12.0 |
| Matplotlib | 3.10.0 |
| PyTorch | 2.14.1+cu130 |
| PyTorch Geometric | 2.8.1 |
| netCDF4 | 1.7.5.1.post1 |
| tqdm | 4.67.3 |
| CodeCarbon | 3.3.1 |

The notebook installation cell pins the same non-PyTorch packages. On Colab, retain the platform-provided CUDA-compatible PyTorch build; the notebook reports the installed version and flags deviations from the reference environment. For local installations, obtain a PyTorch build appropriate for your hardware from the official PyTorch package index. A different build or runtime should be revalidated.

The author successfully executed the revised notebook on 4 December 2026; the December CodeCarbon records document three completed tracking intervals on a T4 GPU.

---

## Access this tutorial

We recommend running this tutorial in Google Colab to access GPU acceleration and manage dependencies. A T4 GPU is recommended for training; the pretrained-checkpoint option avoids retraining on CPU.

<a target="_blank" href="https://colab.research.google.com/github/climatechange-ai-tutorials/graph-neural-networks-for-ocean-forecasting-tutorial/blob/main/notebook/gnn_sst_forecasting_tutorial_fixed.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/>
</a>

Alternatively, clone this repository and run the notebook locally using JupyterLab or Jupyter Notebook.

➡️ [Graph Neural Networks for Ocean Forecasting — tutorial notebook](notebook/gnn_sst_forecasting_tutorial_fixed.ipynb)

**Estimated time to execute end-to-end:** Allow a few minutes for computation on a Colab T4 plus variable setup/download time and exercises. The three December tracking intervals lasted 94–106 seconds (mean 98.37 s); these exclude dependency installation and imports. CPU training may take substantially longer.

**Last successfully tested:** 4 December 2026 (author-reported successful Colab execution; see [December tracking CSV](emissions-reporting/emissions-2026-12-04.csv)).

### Model Information

This tutorial uses a GraphSAGE model implemented with PyTorch Geometric for sea surface temperature anomaly (SSTA) forecasting.

For the model's architecture, intended use, evaluation, and limitations, see:

➡️ [Model card](model-card/model_card.md)

### Dataset Information

- **NOAA ERSSTv5:** global monthly SST on a 2° × 2° grid, downloaded from [NOAA PSL](https://psl.noaa.gov/data/gridded/data.noaa.ersst.v5.html). The tutorial uses data from 1950 onward between 64°S and 62°N, with anomalies computed relative to the training-only 1980–2009 monthly climatology. Land and missing-value cells are excluded and every second longitude is sampled.
- **Published ERA5 research artifacts:** archived forecasts, observations and checkpoints ([Zenodo 10702459](https://doi.org/10.5281/zenodo.10702459)), graph converter ([10702598](https://doi.org/10.5281/zenodo.10702598)), and model code ([10702592](https://doi.org/10.5281/zenodo.10702592)). The notebook uses archived forecasts for comparison and documents the other artifacts for reproduction. No new observational dataset is released.

### Sustainability / Carbon Emissions

CodeCarbon 3.3.1 is integrated into the notebook. On 4 December 2026, three tracking intervals on a Colab T4 averaged 1.923 Wh and 0.515 g CO₂e over 98.37 seconds; the latest recorded estimate was 0.519 g CO₂e. These are hardware- and location-dependent operational estimates covering the instrumented interval, not full notebook wall-clock time. See the [emissions report](emissions-reporting/CARBON_EMISSIONS.md), [December CSV](emissions-reporting/emissions-2026-12-04.csv) and [historical October CSV](emissions-reporting/emissions.csv). The pretrained checkpoint can reduce repeated computation.


---

## Contribute to this tutorial

Please refer to these [GitHub instructions](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project#about-forking) to open a pull request via the "fork and pull request" workflow. 

Pull requests will be reviewed by members of the Climate Change AI Tutorials team for relevance, accuracy, and conciseness.

## Climate Change AI Tutorials
Check out the [tutorials page](https://www.climatechange.ai/tutorials?) on our website for a full list of tutorials demonstrating how AI can be used to tackle problems related to climate change.

## License
Usage of this tutorial is subject to the MIT License.

## Cite

### Plain Text
Vetrova, V., Ning, D., Bryan, K. R., & Koh, Y. S. (2026). Graph Neural Networks for Ocean Forecasting: Predicting Sea Surface Temperature Anomalies and Marine Heatwave Precursors. NeurIPS 2026 Workshop on Tackling Climate Change with Machine Learning, Tutorials Track (accepted).

### BibTeX
```bibtex
@misc{vetrova2026ocean,
  author = {Vetrova, Varvara and Ning, Ding and Bryan, Karin R. and Koh, Yun Sing},
  title = {Graph Neural Networks for Ocean Forecasting: Predicting Sea Surface Temperature Anomalies and Marine Heatwave Precursors},
  year = {2026},
  note = {Accepted at the NeurIPS Workshop on Tackling Climate Change with Machine Learning, Tutorials Track}
}
```

Underlying research: Ning et al. (2024), *Earth and Space Science*, https://doi.org/10.1029/2023EA003455.
