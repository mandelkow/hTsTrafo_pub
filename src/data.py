import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from lightning import LightningDataModule
## NOTE: Data (raw) -> Dataset (samples) -> DataLoader (batches) -> LightningDataModule (train/val DataLoaders)
# torch Dataset : deliver data samples (MapedDataset/__getitem__, IterableDataset/__iter__)
# torch DataLoader : deliver batches of data samples (from Dataset)
# lightning LightningDataModule : init and wrap train_dataloader + val_dataloader

## Global RNG: seed=None in any function below draws from RNG; call set_seed() once to fix all.
# NOTE: Access RNG only via _rng() / data.RNG, not `from data import RNG` (stale after set_seed).
RNG = np.random.default_rng()
# NOTE: Exact numerical reproducibility has only been tested superficially. Two runs with a fixed seed
# did result in identical VLoss and TLoss sequences (up to epoch 22).

def set_seed(seed=None):
    '''seed: int | list[int] | None (OS entropy) -> replace the module-global RNG.'''
    global RNG
    RNG = np.random.default_rng(seed)

def _rng(seed=None):
    '''seed: None -> global RNG; int | list[int] -> fresh independent Generator; Generator -> itself.'''
    return RNG if seed is None else np.random.default_rng(seed)

def _worker_init_fn(worker_id):
    '''Forked DataLoader workers inherit identical copies of RNG -> reseed each worker uniquely.'''
    # torch.initial_seed() = per-epoch base_seed + worker_id, drawn from the main process torch RNG.
    set_seed([worker_id, torch.initial_seed()])

## Signals + Noise
# We simulate multivariate signals with nonlinear dynamics as a series of 2D points moving along a
# parametric Lissajous curve. Each of the signal generating functions returns XY[t,0:L,xy] =
# xy-coordinates for L points progressing along the curve as t increases.
#
# Signals are corrupted by pointwise independent Gaussian noise and zero-mean
# random rigid-body transforms, which the model must learn to undo.
#
# DataSet and DataLoader functions precompute signals and generate noise on the fly.


def LissajousSig( wxy=(2,3), L=None, T=None) -> np.ndarray:
    '''Lissajous curve (sin(wx*2πt), cos(wy*2πt)) sampled at t = T[:] + L[:].
    Input:
        T:   time steps (default 512 steps over [0,1) = the whole curve).
        L:   point offsets along the curve (default 32 points over [0,0.25) = 25% of the curve).
        wxy: (wx,wy) frequencies in cycles per unit t = whole curve.
        wx==0: return a sine wave (t, sin(wy*2πt)) instead of Lissajous.
    Returns:
        XY[t,0:L,xy] = L points in 2D moving along the curve as t increases.
    '''
    L = np.arange(32)/128 if L is None else np.array(L) # 32/128 = 0.25
    T = np.arange(512)/512 if T is None else np.r_[T]
    TL = T[:, None] + L   # TL[T,L] via broadcasting
    wx,wy = wxy
    if wx>0:
        TL *= 2*np.pi
        XY = np.stack( [np.sin(wx*TL), np.cos(wy*TL)], -1) # XY[T,L,xy]
    else: # wx==0 -> sine wave
        XY = np.stack( [ TL, np.sin(2*np.pi*wy*TL)], -1) # XY[T,L,xy]
    return XY # XY[T,L,xy]

def RigidTrafo(XY, R=0, T=0):
    '''Rotate 2D points XY[...,xy] by angle R (int: degrees, float: radians), then translate by T.'''
    if isinstance(R,int): R = R/180*np.pi
    rot_matrix = np.array([[np.cos(R), -np.sin(R)], [np.sin(R), np.cos(R)]])
    XY = XY @ rot_matrix.T + T
    return XY


def new_signal( wxy=(8,8), L=(32,128), T=512, rot=1.0, tra=0.0, std=0.0, seed=None ) -> np.ndarray:
    '''Generate a new random curve along which to sample batches of points.

    Input:
        wxy: (wx,wy) -> LissajousSig with random frequencies up to (wx,wy);
             (0,wy)  -> sine wave; 
        L:   (nL, dL) -> point offsets np.arange(nL)/dL along the curve.
        T:   number of time steps over [0,1).
        rot, tra, std: random rotation, translation and noise of the whole signal, see add_noise.
        seed: seed for the random curve shape.
    Returns:
        float32 array (T, n*2)
    '''
    L = np.arange(L[0])/L[1] # ***
    T = np.arange(T)/T # ***

    # New random Lissajous signal
    rng = _rng(seed)
    wxy = np.r_[wxy]
    wxy = rng.integers(1,wxy+1) * (wxy!=0)
    if wxy[0]==wxy[1]: wxy = rng.integers(1,wxy+1) * (wxy!=0) # Circles are boring.
    xy = LissajousSig( wxy, L=L, T=T) # (T,L,2)

    # NOTE: Random pose and noise are drawn from the global RNG. The above seed fixes only signal shapes.
    xy = add_noise(xy,rot=rot,tra=tra,std=std, seed=None)
    xy = xy.reshape(len(xy), -1).astype(np.float32)  # (T, L*2)
    return xy


def add_noise( xy, rot=0.05, tra=0.05, std=0.01, seed=None ) -> np.ndarray:
    '''Add "geometric" noise to the entire signal and Gaussian noise to each point.
    Apply the same random rot & tra to ALL xy. Then add rand noise to each point coordinate.

    rot : uniformly random rotation angle in [-rot, rot]*pi
    tra : uniformly random translation in [-tra, tra]
    std : SD of Gaussian noise on each coordinate
    '''
    # New random noise
    rng = _rng(seed)
    rot = rng.uniform( -rot, rot)*np.pi # rot[0]
    tra = rng.uniform( -tra, tra, size=2) # tra[xy]
    shape = xy.shape
    xy = xy.reshape(-1,2)
    xy = RigidTrafo( xy, rot, tra) # xy = xy @ R.T + T
    xy = xy + rng.standard_normal(xy.shape)*std
    xy = xy.reshape(shape)
    return xy.astype(np.float32)


def add_noiseT( xy, rot=0.05, tra=0.05, std=0.01, pro=None, seed=None ) -> np.ndarray:
    '''Apply a different random rot+tra to EACH xy[t,:] and rand noise to each xy[...].
    Add "geometric" noise to each xy[t,:].

    xy[t,l,xy]
    rot : rot*pi = SD of Gaussian rotation angle for each xy[t,:]
    tra : SD of Gaussian tra on each xy[t,:]
    std : SD of Gaussian noise on each coordinate
    pro : probability of adding geometric noise (rot+tra)
    '''
    # New random noise
    rng = _rng(seed)
    shape = xy.shape # xy[T,L*xy]
    xy = xy.reshape(len(xy),-1,2) # xy[T,L,xy]
    rot = rng.normal(0,rot,size=len(xy))*np.pi # rot[T]
    tra = rng.normal( 0, tra, size=(len(xy),2)) # tra[T,xy]
    z = xy[:,:,0] + 1j*xy[:,:,1] # z[T,L]
    z = np.exp(1j*rot)[:,None] * z
    z = np.stack([z.real, z.imag], axis=-1) + tra[:,None,:]
    if pro: # apply noise only to a random subset of time steps
        mask = rng.uniform(size=xy[:,:1,:1].shape)<pro
        xy = np.where(mask,z,xy)
    else:
        xy = z

    xy = xy + rng.standard_normal(xy.shape)*std
    xy = xy.reshape(shape)
    return xy.astype(np.float32)


class SlidingWindowDataset(Dataset):
    """Take a multi-channel signal and deliver sliding window sequences with and without noise.

    Args:
        signal:    (n_timesteps, n_channels) float32 array — the full signal time series.
        seq_T:     length of each window in time steps.
        stride:    step between consecutive window start positions (default 1).
        noise_std: SD of Gaussian noise added to x_in per access.
        noise_rot: SD of random rotation per time step (units of pi).
        noise_tra: SD of random translation per time step.
        noise_pro: probability of applying geometric noise (0.0=never, 1.0|None=always)
    Returns (x_in, x_clean) training samples of shape (seq_T, n_channels).
    """

    def __init__(self, signal: np.ndarray, seq_T: int, stride: int = 1,
                 noise_std: float = 0.0, noise_rot: float = 0.0, noise_tra: float = 0.0, noise_pro: float = None):
        self.x         = torch.from_numpy(signal)  # (n_timesteps, n_channels)
        self.seq_T   = seq_T
        self.noise_std = noise_std
        self.noise_rot = noise_rot
        self.noise_tra = noise_tra
        self.noise_pro = noise_pro
        self.starts    = list(range(0, len(signal) - seq_T + 1, stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        s = self.starts[idx]
        x_clean = self.x[s : s + self.seq_T]   # (seq_T, n_channels)
        if self.noise_std or self.noise_rot or self.noise_tra:
            x_in = torch.from_numpy( add_noiseT(x_clean.numpy(),
                rot=self.noise_rot, tra=self.noise_tra, std=self.noise_std, pro=self.noise_pro, seed=None))
        else:
            x_in = x_clean
        return x_in, x_clean


class SyntheticDataModule(LightningDataModule):
    '''Train/val/test DataLoaders of synthetic signals, see new_signal and SlidingWindowDataset.'''

    def __init__(
        self,
        seq_T: int   = 32,
        stride: int   = 32,
        batch_size: int   = 32,
        sig_N: int   = 32,
        sig_wxy: tuple   = (8, 8),
        sig_L: tuple   = (32, 128),
        sig_T: int   = 512,
        sig_std: float = 0.0,
        sig_rot: float = 0.0,
        sig_tra: float = 0.0,
        noise_std: float = 0.0,
        noise_rot: float = 0.0,
        noise_tra: float = 0.0,
        noise_pro: float = None,
        num_workers: int   = 0,
        seed: int = None,
    ):
        super().__init__()
        self.save_hyperparameters() # creates self.hparams (+ checkpoint: seed survives --resume_ckpt)
        if seed is not None: set_seed(seed) # global data.RNG

    # NOTE: Lightning stores state_dict() in each checkpoint and calls load_state_dict() on resume
    # (after __init__), so a resumed run continues the RNG stream instead of restarting it.
    # NOTE: With num_workers>0, noise is drawn in workers (reseeded copies) -> not captured here.
    def state_dict(self):
        return {'rng_state': RNG.bit_generator.state}

    def load_state_dict(self, state_dict):
        if getattr(self, '_new_seed', False): return # explicit seed (incl. null = OS entropy) wins; see train.py
        if 'rng_state' in state_dict: # older checkpoints have none
            RNG.bit_generator.state = state_dict['rng_state']

    # NOTE: DataLoader -> Sl.Win.Dataset -> n_sig * new_signal+add_noiseT -> LissajousSig + add_noise -> RigidTrafo + Gauss
    def one_dataloader(self, n_sig, stride=None, shuffle=False, seed_base=None):
        '''train_/val_/test_dataloader differ only in n_sig, stride, shuffle, seed_base'''
        hp = self.hparams
        par_sig = { k:self.hparams['sig_'+k] for k in 'wxy L T rot tra std'.split() }
        par_dset = { k:self.hparams[k] for k in 'seq_T stride noise_std noise_rot noise_tra noise_pro'.split() }
        if stride: par_dset.update(stride=stride)
        seeds = [None]*n_sig if seed_base is None else np.random.SeedSequence(seed_base).spawn(n_sig)
        DS = [SlidingWindowDataset( new_signal(**par_sig, seed=s), **par_dset) for s in seeds]
        return DataLoader( ConcatDataset(DS), hp.batch_size, shuffle=shuffle, num_workers=hp.num_workers,
                           worker_init_fn=_worker_init_fn if hp.num_workers else None)

    def train_dataloader(self, n_sig=None):
        return self.one_dataloader(n_sig or self.hparams.sig_N, stride=self.hparams.stride, shuffle=True)

    def val_dataloader(self, n_sig=8):
        '''
        When stride = seq_T there is no overlap in time between sequences.
        '''
        return self.one_dataloader(n_sig, stride=self.hparams.seq_T, shuffle=False)

    def test_dataloader(self, n_sig=8):
        # Fixed per-signal seeds (unlike train/val) so the same test curve shapes are used across
        # repeated `trainer.test()` calls on different checkpoints.
        seed = self.hparams.seed if getattr(self, '_new_seed', False) else 49 # fixed, or set via --parstr/--parfile
        stride = self.hparams.seq_T
        return self.one_dataloader(n_sig, stride=stride, shuffle=False, seed_base=seed)
