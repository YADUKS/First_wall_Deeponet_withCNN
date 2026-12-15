# Attribution

This isolated study copies the spatial first-wall physics, sampling, dataset,
FNO, training and evaluation implementation from the adjacent `spatial_study`.
The original study is preserved. The model/training code ultimately derives
from `DeepONet_Breeder_Study`, commit
`83ee88a72c8f1794a91b7f759a0e83a7d3ba379e`, and
`prajwal1798/Feature_Extraction`, commit `6c0d0e1`, under GPL-3.0.
Original source notices are retained. This study is distributed under GPL-3.0;
see the included LICENSE.

The new SIREN branch/trunk implementation follows the periodic activation and
initialisation method of Sitzmann et al., *Implicit Neural Representations with
Periodic Activation Functions*, NeurIPS 2020:
https://proceedings.neurips.cc/paper/2020/hash/53c04118df112c13a8c34b38343b9c10-Abstract.html
and the authors' implementation https://github.com/vsitzmann/siren.
The SIREN implementation here is written for the existing DeepONet interface.

Other references: Lu et al., *Learning nonlinear operators via DeepONet based
on the universal approximation theorem of operators*, Nature Machine
Intelligence (2021); Gnielinski, *New equations for heat and mass transfer in
turbulent pipe and channel flow*, International Chemical Engineering 16 (1976).
