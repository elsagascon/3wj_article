# Supplementary materials for *3wj article*

## About
This repository gathers the code we use to generate and analyse the mechanical simulations presented in the manuscript *3wj article*.

You will find, below, guidelines to install the code, download the raw data and rerun our simulations and analysis.

### Authors
- Of the paper and the work:
  - Olivier Ali ([corresponding](olivier.ali@inria.fr))
- Of this repository specifically:
  - Elsa Gascon
  - Olivier Ali ([contact](olivier.ali@inria.fr))

### Main dependencies
- numpy
- bvpy
- timagetk
- cellcomplex
- timagetk_geometry

## 1. Install

> **Note:**
We developed our numerical pipeline within **macOs**. The procedure described below should therefore work on such operating system.

### Code
You will need `conda` in order to install and run our simulations, you can download it  [here](https://docs.conda.io/en/latest/miniconda.html).

if you are not familiar with `conda`, you can find documentation [here](https://docs.conda.io/projects/conda/en/latest/user-guide/concepts/index.html).

You also need `git` but if you run a linux or macOs distribution, you should have it already on your computer. If not, you can find informations and install procedures [here](https://git-scm.com).

Once `conda` is installed on your computer, run the following lines to clone this git repository and create a dedicated conda environment:


    $: git clone https://gitlab.inria.fr/mosaic/publications/3wj_article.git
    $: cd 3wj_supp
    $: conda env create -f environment.yml -n 3wj
    $: conda activate 3wj

### Data !! TOCHANGE !!
Once the code has been fetched from the repository and the conda environment is set, you need to download the data sets on which the various pieces of code run. This data set is freely available on **Zenodo**, you can find the repository [here](https://zenodo.org/record/4620948#.YFR1CC1h0UF).

To download it directly in the right place:

    $: cd PATH_TO_REPO
    $: cd model
    $: wget https://zenodo.org/record/4620948/files/data.zip?download=1
    $: mv data.zip?download=1 data.zip
    $: unzip data.zip
    $: rm  -rf __MACOSX

> **Note:** The `PATH_TO_REPO` variable should be replaced by the actual path to the folder where the package has be cloned. This path should end with `/seed_sup_mat/`.

At this point, you are all set to start exploring our notebooks and simulations.

## 2. Usage in order to explore our work
All files (data, scripts, notebooks) provided in this repository constitute our simulation & analysis workflow and should be sufficient to reproduce the simulation-related figures of our manuscript (main text and supplementary material). 

You will find two kinds of files within the `src/` module:
- **python scripts** — extension `.py`: encompass methods for mechanical model implementation, analysis and results visualisation.
- **jupyter notebooks** — extension `.ipynb`: encompass figure generation.
The relationships between all these files is depicted in the figure below.

![simu_workflow](./simu_workflow.png)

As mentionned in the manuscript and its supplementaries, two main sets of simulations have been analysed in our study : 
- simulations on artificial structures that mimicks a lateral wall in between two cortex cell files (for which the geimetrical parameters have been quantified in real data);
- & simulations on real structures that have been extracted from the segmentation and meshing of confocal omages of cortex tissues. 

### 2.1. Artificial tissue simulations
#### Mean cell simulation
These simulation is carried on by the **jupyter notebook** `artificial_tissue_simulation.ipynb`. 
A domain that mimicks cell cortex files is generatied using the module `domain_generation.py` and a BVP is assemble and solved using the **bvpy** library. Finally, the results are post-processed and visualized using respectively `simu_analysis.py` & `simu_visu.py`.

#### Parameter space expoloration
Similarly, a parameter space exploration of the geometrical parameters defined in the generation of a mean cell domain is set on the **jupyter notebook** `artificial_tissue_parameter_space_exploration.ipynb`. 

> **Note** : the parameter space exploration can be heavy and time consuming, if desired the results we provide in the data raw can be used for the siulation result anaylsis of this notebook. To do so, the user need to set the pramater `run_simulations` in the first cell after the imports to `False`.

### 2.2. Segmented tissue simulations

#### Extract the meshes
The mesh extraction procedure is detailed and illustrated for each step with a tissue visualization in the **notebook** `root_mesh_extraction.ipynb`.

All the *real meshes* can be generated from the raw data by running the script `script_root_mesh_extraction.py`in a terminal for example with the following command lines :

    $: conda activate 3wj
    $: cd PATH_TO_REPO
    $: python script_root_mesh_extraction.py

> **Note**: For every confocal image on the repository, a file `.ply ` and an image for every intermediary step will be generated. This is possible thanks to the image analysis parameters that are saved on the `Image_parameters.xlsv` file provided with the data. 

Both the notebook and the script uses the same methods defined on the module `mesh_extraction.py` that are overlays of timagetk and cellcomplex functions.

#### Run the simulations
Similarly to the simulations carried on artificial tissues and detailed in the notebook `artificial_tissue_simulations.ipynb`, we assessed the mechanical results of the loading of the segmented meshes. The script `script_segmented_tissues_simulations.py` encompass these simulations. Again, to do once the installation procedure is completed, run the following lines in a new terminal window:
    $: conda activate 3wj
    $: cd PATH_TO_REPO
    $: python script_segmented_tissues_simulations.py

> **Note**: The script will build and solve a Boundary Value Problem for each mesh with the extension .ply provided in the data raw or the one generated in the previous section if followed. 

Once the simulations for segmented tissues has been ran, outputs are recorded within the `data/results/segmented_tissues/` folder. Each run produces a folder named after the mesh used for the given simulation. This folder encompass 12 files : the displacement, the strain, the stress, and the energy; each vector field being saved under 3 extensions : `.xdmf` for the postprocess analysis using **bvpy**, and `_map.hdf5` & `_map.xdmf` for their visulaisation using **Paraview**.

#### Simulation results
Analysis of the outputs of the segmented tissue simulations are performed within **jupyter notebooks**, in the following notebooks :
- `segmented_root_analysis.ipynb` : for single simulation results
- `segmented_root_analysis_compile.ipynb` : for a compiled view of all segmented tissues analysis. 

> **Note:** If you do not want to run the previous section with the mesh extraction and simulation,  but are interested in the output processing and analysis, you can run the notebooks mentionned in this section and uses the data we generated ourselves, archived within the **Zenodo** repository ([link](https://zenodo.org/record/4620948#.YFR1CC1h0UF)).