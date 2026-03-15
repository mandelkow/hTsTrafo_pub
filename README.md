# hTsTrafo: Multivariate Time Series Transformer Demo 
*Author: Hendrik Mandelkow*

> Created with Claude Code as an experimental / educational resource.

### Time Series Transformer
To demonstrate and explore the potential of *time series transformer* models (TST)[^Zerveas21] we train a *masked autoencoder* (MAE) (instplired by PatchTST[^Nie23]) on multivariate time series with complex nonlinear dynamics. The model learns to separate and remove structured but random noise from predictable signal components. Likewise, it can be used to interpolate and extrapolate signal values into the future.

<!-- Footnotes rendered at the bottom of the page. -->
[^Zerveas21]: **TST**: Zerveas, Jayaraman, Patel, Bhamidipaty, Eickhoff (2021). *A Transformer-based Framework for Multivariate Time Series Representation Learning.* KDD 2021. [arXiv:2010.02803](https://arxiv.org/abs/2010.02803)

[^Nie23]: **PatchTST**: Nie, Nguyen, Sinthong, Kalagnanam (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* ICLR 2023. [arXiv:2211.14730](https://arxiv.org/abs/2211.14730) · code: [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST)

### Simulated Data
To generate multivariate time series with complex but consistent (learnable) nonlinear dynamics we simulate a series of points in 2D moving along a parametric (Lissajous) curve. (Picture a convoy of cars driving along a windy road.) At each time step the measured point coordinates are perturbed by a rigid-body transform with zero-mean random translation and rotation components plus independent Gaussian noise for each point. As input the model receives thus corrupted point positions covering part of a closed Lissajous curve and a few consecutive time steps by which the given points advance. The model learns to "denoise" the point positions by undoing the geometric corruption and Gaussian noise.

Using this simple paradigm one may investigate how reconstruction quality depends on model parameters and data characteristics. The mean squared error (MSE) i.e. Euclidean distance of each point from its ideal position on the curve is one suitable cost function and performance metric. The recognizable geometric structure of the data favors visualization as a 2D plot ([Fig. 1](#figure_1)).

##### Figure_1
> Given corrupted data segments as input (red) the trained model reconstructs a close approximation (blue) of the original target curve. The target curves are rotated and translated Lissajous figures.
> ![Plot of noisy input, model output, and original target curves](TrainPar4b3_Ep571_FigTx.png)

## Getting started
```
git clone https://github.com/mandelkow/hTsTrafo_pub.git
cd hTsTrafo_pub
conda env create -f environment.yml # creates the environment "htstrafo"
conda activate htstrafo

python src/train.py --help

python src/train.py # train a new model using default parameters

cp -a src/train_par.yaml ./my_par.yaml
# Edit train_par.yaml if you want.

python src/train.py --parfile my_par.yaml

tensorboard --logdir logs/

python src/train.py --test_ckpt 'logs/**/*.ckpt'

python src/train.py --resume_ckpt 'logs/**/*.ckpt' --parstr '{epochs: 500}'

```
