#!/usr/bin/env python
'''Train or test a masked time-series autoencoder on synthetic data, see `train.py --help`.'''
import argparse, os, sys, re, glob, yaml, shlex, datetime
from pathlib import Path

if os.sep != '/': # NOTE: We assume POSIX paths /
    raise NotImplementedError(f"Expecting path separator '/' but found '{os.sep}'. Unsupported OS?")

import torch
import lightning
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor, TQDMProgressBar, RichModelSummary
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.callbacks.progress.rich_progress import RichProgressBarTheme

from model import MaskedTSAE
from data import SyntheticDataModule


ModelName = 'TsMAE' # *** time series masked auto-encoder

## Hyperparameter defaults. Override via --parfile / --parstr / --resume_ckpt (hparams).
# NOTE: These defaults (HPAR) should be kept in sync with `train_par.yaml`.
HPAR = {
    # ── data ─────────────────────────────────────────────────────────────────
    'seed': None,           # Global seed (for numpy data.RNG + torch); None = random seed.

    'sig_std': 0.0,         # Add Gaussian noise if std >0.
    'sig_rot': 1.0,         # Add random rotation if >0 (unit pi).
    'sig_tra': 0.5,         # Add random translation if >0 (signal amplitude = 1.0).

    'noise_std': 0.05,      # Add Gaussian noise if std >0.
    'noise_rot': 0.1,       # Add random rotation noise if >0 (unit pi).
    'noise_tra': 0.1,       # Add random translation noise if >0 (signal amplitude = 1.0).
    'noise_pro': None,      # Add geometric noise (rot+tra) with probability pro<1.0

    'sig_N': 128,           # nr. of synthetic signals per training dataset
    'sig_wxy': (8, 8),      # Lissajous max. angular speed (WX, WY)
    'sig_T': 512,           # signal time steps T = np.arange(sig_T)/sig_T
    'sig_L': (16, 128),     # signal points and offset at each time step; L = np.arange(sig_L[0])/sig_L[1]

    'seq_T': 64,            # Window length / time steps per model input sequence
    'stride': 64,           # Sliding-window stride
    'batch_size': 32,       # Samples per training batch

    # NOTE: sig_L[0]/sig_L[1] = 1/8 of the full (closed) curve covered by each set of points.
    # sig_T/sig_L[1] = 4 *time* steps between nodes in each set of points.
    # seq_T/sig_T = 1/8 of the full signal curve covered by each sequence in time.
    # patch_size = 1 time step per patch, seq_T/patch_size = # of time*channel patches per seq.

    # ── model ─────────────────────────────────────────────────────────────────
    'patch_size': 1,         # time steps per patch/token (must divide seq_T)
    'd_model': 64,           # Transformer embedding dimension
    'n_heads': 2,            # Number of attention heads
    'n_layers': 2,           # Number of transformer encoder layers
    'd_ff': 128,             # Feed-forward hidden dimension inside each encoder layer
    'dropout': 0.0,          # Dropout probability applied in embedding and encoder layers
    'mask_ratio': 0.0,       # Fraction of patches to mask; 0 disables masking (→ denoising AE)
    'mask_weight': 1.0,      # w in loss = w * MSE(masked) + (1-w) * MSE(unmasked); 1 = masked only (MAE).
    'mask_super': False,     # Supervised masked loss vs. x_clean; else vs. x_in (Noise2Self).
    'causal': False,         # Restrict attention to patches at/before each position

    # ── training ──────────────────────────────────────────────────────────────
    'epochs': 512,          # Maximum number of training epochs
    'lr0': 8e-4,            # Initial learning rate for new models only, ignored with --resume_ckpt
    'lr': 8e-4,             # Resumed learning rate, overridden by lr0 < --resume_ckpt < --parfile < --parstr
    'patience': 64,         # Early-stopping patience (epochs without val/loss improvement)
    'lr_patience': 16,      # ReduceLROnPlateau: epochs w/o val/loss improvement before LR drop
                            # NOTE: patience/lr_patience = 4 LR drops before early stopping
    'lr_factor': 0.8,       # ReduceLROnPlateau: multiply LR by this on each trigger
}

HPAR['lr'] = HPAR['lr0'] # 'lr' must exist, even though main() sets it from lr0 or the checkpoint.

# HPAR keys safe to override in --test_ckpt mode (DataModule hparams only); all other
# keys affect model architecture/training, always loaded verbatim from the checkpoint.
TestPar = {'sig_wxy','sig_T','sig_std','sig_rot','sig_tra',
           'noise_std','noise_rot','noise_tra','noise_pro','batch_size','seed'} # Could include 'stride'
# NOTE: 'stride' could be included, but val_/test_dataloader currently fix stride=seq_T.
# NOTE: sig_L excluded — it changes n_channels (model architecture)

# NOTE: ArchPar - these HPAR keys cannot change when reloading a model checkpoint.
# NOTE: The model could be extended to allow for a variable `seq_T`.
ArchPar = {'seq_T','sig_L','patch_size','d_model','n_heads','n_layers','d_ff'}


def TbLogDirNameVer(ckpt_path):
    '''Split a checkpoint path into (log dir, name, version) for TensorBoardLogger.'''
    assert (m := re.match(r'(.+)/([^/]+)/([^/]+_\d+)/', ckpt_path)), f'Cannot parse log path: {ckpt_path}'
    return m.groups()


def hglobt(path, key=os.path.getmtime):
    '''Expand any wildcards in `path` and return the most recently modified match.
    None passes through; no match raises FileNotFoundError.
    '''
    if path is None: return None
    if not (matches := glob.glob(path, recursive=True)):
        raise FileNotFoundError(f'No checkpoint matches: {path}')
    return max(matches, key=key)


# NOTE: Use --parfile, --parstr to reduce the number of CLI arguments.
def parse_args():
    p = argparse.ArgumentParser(description='Train Masked TS Autoencoder')
    p.add_argument('--parstr', type=str, default=None,
                   help='YAML string parameters take precedence: --parstr "{lr: 0.01, batch_size: 64}"')
    p.add_argument('--parfile', type=str, nargs='+', action='extend', default=[],
                   help='YAML file(s) (e.g. train_par.yaml) override DEFAULTS and --resume_ckpt; later files override earlier ones.')
    p.add_argument('--resume_ckpt', type=str, default=None,
                   help='Resume training from checkpoint file; wildcards target the most recent match (e.g. `logs/**/*.ckpt`)')
    p.add_argument('--reset_best', action='store_true',
                   help='With --resume_ckpt: discard the resumed best val/loss; force a new "best" checkpoint.')
    p.add_argument('--test_ckpt', type=str, default=None,
                   help='Test model from checkpoint file; wildcards target the most recent match (e.g. `logs/**/*.ckpt`)')
    p.add_argument('--Fig', type=str, nargs='+', choices=MaskedTSAE.Figs, default=MaskedTSAE.Figs,
                   help='Figures logged at validation/test: DAE (plot_recon), SEQ (plot_recon_seq), '
                        'MAE (plot_recon_mask, needs mask_ratio > 0). Default: all.')
    p.add_argument('--info', type=str, nargs='?', const='torch', default=None, choices=['torch', 'light', 'rich'],
                   help='Print model.summary() and exit without training/testing: '
                        '--info [torch] → torchinfo.summary, --info light → Lightning ModelSummary, '
                        '--info rich → Lightning RichModelSummary. ')
    p.add_argument('--pbar', type=str, choices=['tqdm', 'rich'], default='tqdm',
                   help='Training progress bar: tqdm (compact TQDMProgressBar) or rich (RichProgressBar). '
                        'No bar if stdout is not a TTY (e.g. nohup).')

    return p


def main():
    parser = parse_args()
    args = parser.parse_args()
    args.resume_ckpt = hglobt(args.resume_ckpt)
    args.test_ckpt   = hglobt(args.test_ckpt)
    assert not (args.resume_ckpt and args.test_ckpt), '--resume_ckpt and --test_ckpt are mutually exclusive.'

    ## Override Hpar < ckpt < --parfile < --parstr
    Hpar = dict(HPAR)
    Inpar = dict()
    ckpt_path = args.resume_ckpt or args.test_ckpt

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location='cpu')
        ModelPar = ckpt.get('hyper_parameters', {})
        DataPar = ckpt.get('datamodule_hyper_parameters', {})
        CkptPar = DataPar | ModelPar # = {**DataPar, **ModelPar}
        print(f'{"Testing" if args.test_ckpt else "Resuming from"} {ckpt_path} at epoch= {ckpt['epoch']}.\n')
        if not ModelPar: print('Warning: Found no model parameters in checkpoint.')
        if not DataPar: print('Warning: Found no datamodule parameters in checkpoint.')

        Hpar.update( { k:v for k,v in CkptPar.items() if k in Hpar} )
        _ArchPar = { k:v for k,v in CkptPar.items() if k in ArchPar }

    for f in args.parfile: # later files override earlier ones
        Inpar.update( yaml.safe_load(Path(f).read_text()) or {} )
        if unknown := Inpar.keys() - Hpar.keys():
            raise ValueError(f'Unknown parameter(s) in --parfile {f}: {sorted(unknown)}')
    Hpar.update(Inpar)

    if args.parstr is not None:
        Inpar.update( yaml.safe_load(args.parstr.replace(':',': ')) or {} ) # make sure there is space
        if unknown := Inpar.keys() - Hpar.keys():
            raise ValueError(f'Unknown parameter(s) in --parstr: {sorted(unknown)}')
        Hpar.update(Inpar)

    if args.test_ckpt is not None and (bad := Inpar.keys() - TestPar):
        raise ValueError(f'Cannot override model/training hparam(s) in test mode: {sorted(bad)}')

    if args.resume_ckpt is not None and (bad := {k for k in Inpar.keys() & _ArchPar.keys() if Inpar[k] != _ArchPar[k]}):
        raise ValueError(f'Cannot override model architecture hparam(s) in resume mode: {sorted(bad)}')

    if args.resume_ckpt is not None:
        Hpar['epochs'] += ckpt['epoch']+1 # Correct training epoch after resume!
    else:
        Hpar['lr'] = Hpar['lr0'] # +++ lr0 = initial LR for new models; ignored on resume

    ## Finally, copy defaults and inputs to args, which is used for model construction.
    for k, v in Hpar.items(): setattr(args, k, v) # +++ args <- Hpar

    ## Seed torch (shuffle, weight init, worker base_seed); SyntheticDataModule(seed) seeds data.RNG
    if args.seed is not None:
        lightning.seed_everything(args.seed)

    ## +++ Instantiate DataModule ----------------------------------------------
    Dmod = SyntheticDataModule(
        seq_T=args.seq_T,
        stride=args.stride,
        batch_size=args.batch_size,
        sig_N=args.sig_N,
        sig_wxy=args.sig_wxy,
        sig_L=args.sig_L,
        sig_T=args.sig_T,
        sig_std=args.sig_std,
        sig_rot=args.sig_rot,
        sig_tra=args.sig_tra,
        noise_std=args.noise_std, # data-side augmentation; 0 = no noise
        noise_rot=args.noise_rot,
        noise_tra=args.noise_tra,
        noise_pro=args.noise_pro,
        seed=args.seed,
    )
    Dmod._new_seed = 'seed' in Inpar # see SyntheticDataModule.load_state_dict

    ## On resume, reuse a checkpoint's log dir for additional TensorBoard logging.
    # Eg: LogDir, LogName, LogVer = re.match(r'(.+/)([^/]+)/([^/]+_\d+)/', f"logs/{ModelName}/ver_0001/").groups()
    if ckpt_path is None: # create a new (incremented) log dir
        if LogDir := glob.glob(f"logs/{ModelName}/ver_*[0-9]/"): # ***
            LogDir = max( LogDir, key=lambda p: int(re.findall(r'_(\d+)/', p)[-1]))
        else:
            LogDir = f'logs/{ModelName}/ver_0000/'
        LogDir, LogName, LogVer, n = re.match(r'(.+)/([^/]+)/([^/]*?)(\d+)/', LogDir).groups() # split for TBoard
        LogVer = f'{LogVer}{int(n)+1:04d}'
    else: # use the existing log dir
        LogDir, LogName, LogVer = TbLogDirNameVer(ckpt_path)

    if True or not args.info: # *** exclude --info runs from history?
        with open('train_hist.txt', 'a') as f: # *** append CLI call + run dir
            #< f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {LogDir}/{LogName}/{LogVer}  python {shlex.join(sys.argv)}\n")
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {LogDir}/{LogName}/{LogVer}"+
                    f"  python {shlex.join(sys.argv)}{f'  # ckpt= {ckpt_path}' if ckpt_path else ''}\n")

    if args.test_ckpt is not None:
        model = MaskedTSAE.load_from_checkpoint(args.test_ckpt)
        model.test_epoch = ckpt['epoch']
        model.Figs = args.Fig
        if args.info: model.summary(args.info, args.batch_size); return # +++ --info
        trainer = lightning.Trainer(
            logger=TensorBoardLogger(LogDir, name=LogName, version=LogVer),
            enable_progress_bar=sys.stdout.isatty(), # no bar if stdout → file (nohup)
            log_every_n_steps=5,
        )
        trainer.test(model, Dmod)
        print(f"\nTest loss: {trainer.callback_metrics.get('test/loss', float('nan')):.6f}")
        print(f'View results: tensorboard --logdir {LogDir}')
        return # +++

    ### Stop here after trainer.test() ------------------------------------

    ## Training -----------------------------------------------------------------
    model = MaskedTSAE( # ++++
        seq_T=args.seq_T,
        n_channels=args.sig_L[0]*2, # new_signal() → (T, sig_L[0]*2)
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        mask_ratio=args.mask_ratio,
        mask_weight=args.mask_weight,
        mask_super=args.mask_super,
        causal=args.causal,
        lr=args.lr,
        lr_patience=args.lr_patience,
        lr_factor=args.lr_factor,
    )
    model._new_lr = 'lr' in Inpar # see MaskedTSAE.on_load_checkpoint
    model.Figs = args.Fig # see MaskedTSAE._log_test_fig
    model._new_lr_sched = bool({'lr_patience', 'lr_factor'} & Inpar.keys()) # see MaskedTSAE.on_load_checkpoint

    if args.info: model.summary(args.info, args.batch_size); return # +++ --info: stop before Trainer/fit

    ## Customize the progress bar:
    class _PbarMetricsMix:
        '''Progress-bar mixin (TQDM, Rich): drop v_num, rename val/loss, train/loss -> VLoss, TLoss, and add the current LR.'''
        def get_metrics(self, trainer, pl_module):
            '''Customize the trainer's dict of metrics for prog_bar output.'''
            items = super().get_metrics(trainer, pl_module)
            items.pop('v_num', None)
            if 'val/loss' in items: items['VLoss'] = items.pop('val/loss')
            if 'train/loss' in items: items['TLoss'] = items.pop('train/loss')
            if trainer.optimizers: items['LR'] = f"{trainer.optimizers[0].param_groups[0]['lr']:.2e}"
            return items

    class _RichProgressBarOw(_PbarMetricsMix, RichProgressBar):
        '''RichProgressBar with _PbarMetricsMix metrics.'''

    class _TQDMProgressBarOw(_PbarMetricsMix, TQDMProgressBar):
        '''Drop the bar glyph, elapsed/remaining time, and it/s rate; keep percentage and batch count.
        Metrics: see _PbarMetricsMix.'''
        def init_train_tqdm(self):
            bar = super().init_train_tqdm()
            bar.bar_format = "{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt}{postfix}"
            return bar
        def init_validation_tqdm(self):
            bar = super().init_validation_tqdm()
            bar.bar_format = "{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt}{postfix}"
            return bar

    Pbar = {'tqdm': lambda: _TQDMProgressBarOw(),
            'rich': lambda: _RichProgressBarOw(theme=RichProgressBarTheme(metrics_format='.3e')), # *** default .3f shows small losses as 0.000
           }[args.pbar]

    ## Customize EarlyStopping CB to override old patience and add \n to logging output.
    class _EarlyStoppingOw(EarlyStopping):
        '''
        Prevent load_state_dict from overwriting input parameter "patience" (--parstr,--parfile).
        '''
        def __init__(self, *a, new_patience, **kw):
            super().__init__(*a, **kw)
            self._new_patience = new_patience

        def load_state_dict(self, state_dict):
            '''This CB can modify state_dict before it gets applied (loaded).'''
            if self._new_patience: state_dict = {**state_dict, 'patience': self.patience}
            super().load_state_dict(state_dict)

        @staticmethod
        def _log_info(trainer, message, log_rank_zero_only):
            '''Prepend "\\n" so the message doesn't run into the still-open progress bar line.'''
            EarlyStopping._log_info(trainer, '\n' + message, log_rank_zero_only)

    ## Customize ModelCheckpoint CB to optionally forget the resumed best val/loss.
    class _ModelCheckpointOw(ModelCheckpoint):
        '''
        Lightning restores best_model_score (and related best-tracking fields) from the
        resumed checkpoint whenever dirpath matches (see load_state_dict below); --reset_best
        discards that, so the resumed run starts tracking a new "best" from scratch.
        '''
        def __init__(self, *a, reset_best, **kw):
            super().__init__(*a, **kw)
            self._reset_best = reset_best

        def load_state_dict(self, state_dict):
            if self._reset_best: state_dict = {**state_dict, 'best_model_score': None}
            super().load_state_dict(state_dict)

    ## FitLoop's "`Trainer.fit` stopped: ..." message has the same run-into-the-bar issue; patch it too.
    import lightning.pytorch.loops.fit_loop as _fit_loop
    _fit_loop_rank_zero_info = _fit_loop.rank_zero_info
    _fit_loop.rank_zero_info = lambda msg, *a, **kw: _fit_loop_rank_zero_info('\n' + msg, *a, **kw)

    trainer = lightning.Trainer( # ++++
        max_epochs=args.epochs,
        logger=TensorBoardLogger(LogDir, name=LogName, version=LogVer, default_hp_metric=False),
        callbacks=[
            #> EarlyStopping(monitor='val/loss', patience=args.patience, mode='min', verbose=True),
            _EarlyStoppingOw(monitor='val/loss', patience=args.patience, mode='min', verbose=True,
                               new_patience='patience' in Inpar),
            #> ModelCheckpoint(monitor='val/loss', save_top_k=1, mode='min', filename='best'),
            _ModelCheckpointOw(monitor='val/loss', save_top_k=1, mode='min', filename='best',
                                 reset_best=args.reset_best),
            LearningRateMonitor(logging_interval='epoch'),
            RichModelSummary(max_depth=4), # replaces default ModelSummary(max_depth=1) at fit start
        ] +([Pbar()] if sys.stdout.isatty() else []),
        enable_progress_bar=sys.stdout.isatty(), # no bar if stdout → file (nohup)
        log_every_n_steps=5,
    )

    trainer.fit(model, Dmod, ckpt_path=args.resume_ckpt) # ++++
    # NOTE: model.hparams and Dmod.hparams are combined and written to logger.log_dir/hparams.yaml.
    # This file is not overwritten (updated) by --resume_ckpt unless renamed first.

    # NOTE: Lightning.Trainer.fit(..., ckpt_path=...) reloads model weights and the optimizer, scheduler and
    # callback states. To override restored values like LR or patience, they must be modified after
    # loading using callbacks like on_load_checkpoint() and _EarlyStoppingOw.
    # https://lightning.ai/docs/pytorch/stable/common/checkpointing_basic.html

    best_val = trainer.callback_metrics.get('val/loss', float('nan'))
    print(f'\nBest val/loss: {best_val:.6f}')
    print('View training curves: tensorboard --logdir logs/')
    # To switch to Weights & Biases, replace TensorBoardLogger with:
    #   from lightning.pytorch.loggers import WandbLogger
    #   WandbLogger(project='masked-ts-ae')


if __name__ == '__main__':
    main()
