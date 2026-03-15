# Inspired by: https://github.com/yuqinie98/patchtst

import math, pathlib, re, os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.nn.functional as tfun
import lightning

def hfileincx( fname: str) -> str:
    """Create an available (non-existent) file name by appending or increasing a number preceding the extension.
    E.g.
    path/file.mp3 -> path/file_01.mp3
    path/file001.ext -> path/file002.ext
    """
    while os.path.exists(fname):
        S, N, E = re.match(r'(.*?)(\d*)((?:\.[^/\\]*)?)$', fname).groups()
        fname = f'{S}{int(N)+1:0{len(N)}d}{E}' if N else f'{S}_00{E}'
    return fname

class addSinPosEnc(nn.Module):
    '''Classic Sinusoidal Positional Encoding (Vaswani2017)

    PE(p,d) = cos( p / 10000^(d//2*2/D)) if mod(d,2) else sin( p / 10000^(d//2*2/D))
    PE(p,d=0::2) = sin( p / 10000^(d//2*2/D))
    PE(p,d=1::2) = cos( p / 10000^(d//2*2/D))
    PE(p,d) = sin( p / 10000^(d//2*2/D) + (d%2)*np.pi/2)
    '''
    def __init__(self, L: int, D: int):
        super().__init__()
        # PE = torch.arange(L).unsqueeze(1).float() / torch.pow( 10000, torch.arange(0,D,2).float()/D)
        PE = torch.arange(L).unsqueeze(1).float() * torch.exp( torch.arange(0,D,2).float() * (-math.log(10000.0)/D))
        PE = torch.stack([ torch.sin(PE), torch.cos(PE)], -1).reshape(1,L,-1)[:,:,:D] # PE[:1,:L,:D]
        self.register_buffer('PE', PE)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, d_model)
        return x + self.PE[:, :x.size(1)]


# NOTE: The LightningModule defines not only the model and forward methods but also 
# configure_optimizer, training_step, validation_step, etc.
class MaskedTSAE(lightning.LightningModule):
    """
    Masked Autoencoder for multivariate time series.

    Input/output shape: (B, T, C)  — batch, time steps, channels.

    Args:
        patch_size:  Time steps per patch; [B,T,C] -> [B, T//patch_size, C*patch_size]
        mask_ratio:  Fraction of patches replaced by the learned [MASK] token.
                     0 | None -> no masking, loss = MSE(all patches, x_clean).
        mask_weight: w in loss = w * masked + (1-w) * unmasked; w < 0 -> 1 + w.
                     1 -> masked patches only (vanilla MAE). Unmasked target is always x_clean.
        mask_super:  target of the masked loss: True -> x_clean, False -> x_in (unsupervised, Noise2Self).

    """
    #> Figs = ('DAE','SEQ','MAE') # *** Default figures of _log_test_fig(); override via train.py --Fig
    Figs = ('SEQ','MAE') # *** Default figures of _log_test_fig(); override via train.py --Fig
    # TODO: Let's come up with better figure names.
    def __init__(
        self,
        seq_T:           int   = 256,
        n_channels:      int   = 8,
        patch_size:      int   = 16,
        d_model:         int   = 64,
        n_heads:         int   = 4,
        n_layers:        int   = 3,
        d_ff:            int   = 128,
        dropout:         float = 0.1,
        mask_ratio:      float = 0.4,   # 0 / None disables masking (→ denoising AE)
        mask_weight:     float = 1.0,   # w in loss = w * masked + (1-w) * unmasked
        mask_super:      bool  = False, # supervised: masked loss vs. x_clean (else vs. x_in, Noise2Self)
        causal:          bool  = False, # restrict attention to patches at/before each position
        lr:              float = 3e-4,
        lr_patience:     int   = 30,    # ReduceLROnPlateau: epochs w/o val/loss improvement before LR drop
        lr_factor:       float = 0.9,   # ReduceLROnPlateau: multiply LR by this on each trigger
    ):
        super().__init__()
        if mask_weight < 0: mask_weight += 1.0 # -w_unmasked -> 1-w_unmasked; must precede save_hyperparameters()
        assert 0 <= mask_weight <= 1, 'mask_weight must be in [-1, 1]'
        self.save_hyperparameters() # Save init args to self.hparams, checkpoints and logger.log_dir/hparams.yaml
        # NOTE: `hparams.yaml` combines the hparams of the LightningModule and the DataModule.

        assert seq_T % patch_size == 0, "seq_T must be divisible by patch_size"
        self.n_patches = seq_T // patch_size
        self.patch_dim = patch_size * n_channels  # input dim per token

        # ── layers ───────────────────────────────────────────────────────────
        self.patch_embed = nn.Linear(self.patch_dim, d_model)
        self.mask_token  = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02) # init mask = random token

        self.pos_enc  = addSinPosEnc(self.n_patches, d_model)
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True,
            norm_first=True,   # pre-norm: more stable training from scratch
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.decoder  = nn.Linear(d_model, self.patch_dim)

        self.test_epoch = None # set externally to the ckpt's epoch; trainer.test() never advances self.current_epoch

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor, mask: torch.Tensor | bool | float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:    (B, T, C)  — input, possibly noisy.
            mask: optional (B, n_patches) bool tensor, True at positions to hide.
            mask = torch.Tensor : Use the explicit mask
            mask = None : Create a random mask if in training mode and mask_ratio > 0
            mask = True : Create a random mask if mask_ratio > 0
            mask = 0.2 : Create a random mask with mask_ratio = 0.2
            Otherwise mask = zeros()

        Returns:
            x_hat : (B, n_patches, patch_dim)  reconstructed patches
            mask  : (B, n_patches)             True where patch was masked
                                               (all-False if none applied)
        """
        B, T, C = x.shape

        # patchify → embed
        x_p = x.reshape(B, self.n_patches, self.patch_dim)          # (B, N, patch_dim)
        x_e = self.patch_embed(x_p)                                 # (B, N, d_model)

        # masking: explicit mask wins; else random masking only while training.
        # Done *before* the positional encoding so masked positions keep their
        # location (MAE-style: mask_token + PE), not a bare position-less token.
        mask_ratio, mask = (mask, True) if isinstance(mask, float) else (self.hparams.mask_ratio, mask)
        if mask_ratio and (mask is True or mask is None and self.training):
            mask = torch.rand(B, self.n_patches, device=x.device) < mask_ratio
        if isinstance(mask, torch.Tensor):
            x_e = torch.where( ~mask.unsqueeze(-1), x_e, self.mask_token)
        else:
            mask = torch.zeros(B, self.n_patches, dtype=torch.bool, device=x.device)

        # positional encoding → dropout
        x_e = self.emb_drop(self.pos_enc(x_e))                     # (B, N, d_model)

        # Create a causal mask if hparams.causal is true.
        Cmask = nn.Transformer.generate_square_subsequent_mask(self.n_patches, device=x.device) \
            if self.hparams.causal else None
        # For efficient execution tell nn.TransformerEncoder that the input mask (Cmask) is_causal=True.
        z = self.encoder(x_e, mask= Cmask, is_causal= bool(self.hparams.causal) or None)    # (B, N, d_model)
        x_hat = self.decoder(z)      # (B, N, patch_dim)
        return x_hat, mask

    def reconstruct(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run forward and reshape output to (B, T, C) for visualisation.

        Pass an explicit `mask` to impute specific patches; with no mask in eval
        mode the input is autoencoded without masking (deterministic).
        """
        x_hat, _ = self(x, mask=mask)
        return x_hat.reshape(x.shape[0], self.hparams.seq_T, self.hparams.n_channels) # cat patches

    # ── training ──────────────────────────────────────────────────────────────

    def _step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        '''Shared train/val/test step -> (loss, loss_masked, loss_unmasked, mask)
        '''
        x_in, x_clean = batch     # noisy input + clean target; noise added in DataModule
        B = x_clean.shape[0]
        # NOTE: Random masking applies to train, val and test alike.
        x_hat, mask = self( x_in, mask= self.hparams.mask_ratio or None)
        target = x_clean.reshape(B, self.n_patches, self.patch_dim) # reshape same as .forward()

        if bool(self.hparams.mask_ratio):
            loss_m = tfun.mse_loss( x_hat[mask], target[mask]) if mask.any() else None
            loss_u = tfun.mse_loss( x_hat[~mask], target[~mask]) if (~mask).any() else None
            if self.hparams.mask_super: # Supervised masked learning (mask_super: true).
                loss = loss_m
                #> loss = None if loss_m is None else loss_m.clone() # Copy, safer but unnecessary?!
            else: # Self-supervised, see Noise2Self (Batson & Royer, 2019)
                # NOTE: loss_m (vs. clean target) is logged separately from the training loss.
                loss = tfun.mse_loss( x_hat[mask], x_in.reshape(target.shape)[mask]) if mask.any() else None
            if loss is None: loss = (x_hat * 0).sum() # keep graph for fully transparent mask
            if (w := self.hparams.mask_weight) != 1 and loss_u is not None:
                loss = w * loss + (1-w) * loss_u # +++ out-of-place assignment, loss_m untouched

        else:
            loss = tfun.mse_loss(x_hat, target)
            loss_m = loss_u = None

        return loss, loss_m, loss_u, mask

    def training_step(self, batch, _): # mandatory method of LightingModule
        '''LightningModule.training_step( batch, batch_idx) -> loss'''
        loss, *_ = self._step(batch)
        # Send the metric to the logger and the progress bar:
        self.log('train/loss', loss, prog_bar=True,  on_step=False,  on_epoch=True)
        # self.log('train/mask_ratio', mask.float().mean(),   prog_bar=False, on_step=False, on_epoch=True)
        return loss

    def _log_split_losses(self, tag: str, loss_m: torch.Tensor, loss_u: torch.Tensor | None):
        '''Log masked/unmasked MSE separately (only meaningful when mask_ratio > 0).'''
        for k, v in dict(loss_masked=loss_m, loss_unmasked=loss_u).items():
            if v is not None: self.log(f'{tag}/{k}', v, on_step=False, on_epoch=True)

    def validation_step(self, batch, batch_idx): # optional method of LightingModule
        '''Compute loss, log and plot'''
        loss, loss_m, loss_u, _ = self._step(batch)
        ## Send the validation loss to the logger and the prog_bar:
        self.log('val/loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        self._log_split_losses('val', loss_m, loss_u)
        if batch_idx == 0 and self.current_epoch % 10 == 0 \
            and self.logger is not None and not self.trainer.sanity_checking:
            self._log_test_fig(batch, 'val/fig', f'val_{self.current_epoch:06d}.png')

    def test_step(self, batch, batch_idx): # optional method of LightingModule
        '''Compute loss, log and plot; called by trainer.test() (train.py --test_ckpt).'''
        loss, loss_m, loss_u, _ = self._step(batch)
        self.log('test/loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        self._log_split_losses('test', loss_m, loss_u)
        if batch_idx == 0 and self.logger is not None:
            epoch = self.test_epoch or self.current_epoch
            self._log_test_fig(batch, 'test/fig', f'test_{epoch:06d}.png', epoch)

    def summary(self, mode: str = 'torch', batch_size: int = 1):
        '''
        Args:
            mode: 'torch' → torchinfo.summary; 'light' → Lightning ModelSummary; 'rich' → Lightning RichModelSummary.
            batch_size: B of the dummy input (B, seq_T, n_channels); scales shapes, mult-adds, activation MB.
        '''
        if mode in ('light', 'rich'):
            from lightning.pytorch.utilities.model_summary import ModelSummary
            self.example_input_array = torch.zeros(batch_size, self.hparams.seq_T, self.hparams.n_channels) # enables In/Out sizes
            S = ModelSummary(self, max_depth=4)
            if mode == 'light':
                print(S)
                return
            # NOTE: RichModelSummary is a Trainer callback; its static summarize() is fed as in ModelSummary.on_fit_start (Lightning 2.6)
            from lightning.pytorch.callbacks import RichModelSummary
            RichModelSummary.summarize(S._get_summary_data(), S.total_parameters, S.trainable_parameters,
                                       S.model_size, S.total_training_modes, total_flops=S.total_flops)
            return
        from torchinfo import summary
        summary(self, input_size=(batch_size, self.hparams.seq_T, self.hparams.n_channels),
                 col_names=["input_size", "output_size", "num_params", "trainable"], depth=4)

    def configure_optimizers(self): # +++
        '''mandatory LightingModule.configure_optimizers() -> optimizer or dict(optimizer=..., lr_scheduler=...)'''
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau( opt, mode='min', factor=self.hparams.lr_factor, 
                                                         min_lr=1e-6, patience=self.hparams.lr_patience, cooldown=0)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'monitor': 'val/loss'}}

    def on_train_start(self):
        '''Register a named hp_metric so TensorBoard's HPARAMS tab can compare runs on val/loss.'''
        # NOTE: Requires TensorBoardLogger(..., default_hp_metric=False).
        self.logger.log_hyperparams(self.hparams, {'val/loss': float('nan')})

    def on_load_checkpoint(self, checkpoint):
        '''Override the learning rate and scheduler settings stored in a checkpoint.
        Called *before* the checkpoint is applied to the optimizer and scheduler states
        (`trainer.fit(...,ckpt_path=...)`). See --parstr, --parfile, --resume_ckpt.
        '''
        ## Override LR in opt_state and sched_state:
        if getattr(self, '_new_lr', False): # if self._new_lr == True:
            # Reset the LR for all model parameters and the LR scheduler.
            for opt_state in checkpoint.get('optimizer_states', []):
                for group in opt_state['param_groups']:
                    group['lr'] = self.hparams.lr
            for sched_state in checkpoint.get('lr_schedulers', []):
                if 'base_lrs' in sched_state:
                    sched_state['base_lrs'] = [self.hparams.lr] * len(sched_state['base_lrs'])
                if '_last_lr' in sched_state:
                    sched_state['_last_lr'] = [self.hparams.lr] * len(sched_state['_last_lr'])

        ## Override factor and patience in sched_state for ReduceLROnPlateau:
        if getattr(self, '_new_lr_sched', False):
            for sched_state in checkpoint.get('lr_schedulers', []):
                if 'factor'   in sched_state: sched_state['factor']   = self.hparams.lr_factor
                if 'patience' in sched_state: sched_state['patience'] = self.hparams.lr_patience

    # ── visualization ────────────────────────────────────────────────────────

    def _log_test_fig(self, batch, tb_tag, fname, epoch=None, Figs=None):
        '''Plot figures + add to Tensorboard logger + save to fig_dir.

        See e.g. test_step():
            epoch = self.test_epoch or self.current_epoch
            self._log_test_fig(batch, 'test/fig', f'test_{epoch:06d}_01.png', epoch)

        Figs: List of figure tags to plot, default: ['DAE','SEQ','MAE']:
            'DAE' -> plot_recon()
            'SEQ' -> plot_recon_seq()
            'MAE' -> plot_recon_mask(), only if mask_ratio > 0
            Output files: logs/*/*/fig/<prefix>_<tag>.png
            See also `train.py --Fig DAE SEQ MAE`
        '''
        # NOTE: Need to pass epoch, bc `.current_epoch` is 0 in the trainer.test regime.
        epoch = self.current_epoch if epoch is None else epoch

        DL = self.trainer.test_dataloaders if self.trainer.testing else self.trainer.val_dataloaders
        Bmax = len(DL.dataset.datasets[0]) # windows per signal; DS = ConcatDataset([SlidingWindowDataset]*n_sig)

        figs = {}
        for tag in Figs or self.Figs:
            match tag:
                case 'DAE': figs[tag] = self.plot_recon(batch,t=0,Bmax=Bmax)
                case 'SEQ': figs[tag] = self.plot_recon_seq(batch,Bmax=Bmax)
                case 'MAE':
                    if self.hparams.mask_ratio: 
                        figs[tag] = self.plot_recon_mask(batch, Bmax=Bmax)
                case _: raise ValueError(f'Unknown figure tag: {tag!r}')

        for fig_tag, fig in figs.items():
            self.logger.experiment.add_figure(f'{tb_tag}_{fig_tag}', fig, global_step=epoch) # +++
            if True: # *** Also save to fig_dir.
                fig_dir = pathlib.Path(self.logger.log_dir) / 'fig'
                fig_dir.mkdir(parents=True, exist_ok=True)
                fn = re.sub(r'\.[^/\\]+$', r'',fname) # remove any extensions
                fn = hfileincx(f'{fig_dir}/{fn}_{fig_tag}.png')
                # WARNING: Without fig_tag hfileincx() might increase epoch number in fname!
                fig.savefig(fn)
            plt.close(fig)


    def plot_recon1(self, batch: tuple[torch.Tensor, torch.Tensor], t:int|slice = 0, Bmax:int|None = 8):
        """Overlay clean / noisy / reconstructed points (x,y pairs) at time step `t` in a single panel.

        Args:
            batch: (x_in[B,T,L*2], x_clean) as returned by SlidingWindowDataset.
            t:     [int|slice] time step(s) to plot.
            Bmax:  cap on batch items overlaid (None = all).
        Returns:
            matplotlib Figure — pass to `SummaryWriter.add_figure` for TensorBoard.
        """
        x_in, x_clean = batch # x[B,T,L*xy]
        with torch.no_grad():
            x_hat = self.reconstruct(x_in)

        ## Select B < Bmax sequence samples and time point(s) t to plot:
        B = x_clean.shape[0] # nr of sequence samples in the batch
        if Bmax: B = min(B, Bmax)
        assert x_in.shape[-1] % 2 == 0, 'Expecting an even number of coordinates (xy).'
        L = x_in.shape[-1]//2
        xy   = x_clean[:B, t].cpu().numpy().reshape(-1, L, 2)
        xy_n = x_in[:B, t].cpu().numpy().reshape(-1, L, 2)
        xy_h = x_hat[:B, t].cpu().numpy().reshape(-1, L, 2)

        fig, ax = plt.subplots(1,1, figsize=(5,5)) # 500x500 px at dpi=100
        with plt.rc_context({'lines.linewidth':1, 'lines.markersize': 3, 'lines.markerfacecolor':'none',
            'lines.markeredgewidth':1}): # lw, mfc, mew, c='0.7'
            for b in range(len(xy)):
                # NOTE: Each seq (b) represents part of a signal curve. The whole curve may be revealed by
                # plotting multiple segments in one axes.
                ax.plot(xy[b,:,0], xy[b,:,1], ':k.', markevery=[0], label='target' if b == 0 else None)
                ax.plot(xy_n[b,:,0], xy_n[b,:,1], ':r.', markevery=(0,2), label='input'  if b == 0 else None)
                ax.plot(xy_h[b,:,0], xy_h[b,:,1], ':b.', markevery=(0,2), label='output' if b == 0 else None)

        ax.set_aspect('equal')
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.grid(True)
        ax.legend()
        ax.set_title('plot_recon')
        return fig


    def plot_recon(self, batch: tuple[torch.Tensor, torch.Tensor], t:int = 0, Bmax:int = 8, RC=(2,2)):
        """Overlay clean / noisy / reconstructed points (xy) at time step `t`.

        Args:
            batch: (x_in[B,T,L*2], x_clean) as returned by SlidingWindowDataset.
            t:     time step to plot.
            Bmax:  nr. of batch items overlaid per panel.
            RC:    (rows, columns) of panels.
        Returns:
            matplotlib Figure — pass to `SummaryWriter.add_figure` for TensorBoard.
        """
        x_in, x_clean = batch # x[B,T,L*xy]
        with torch.no_grad():
            x_hat = self.reconstruct(x_in)

        ## Select up to Bmax sequence samples per panel and time point t to plot:
        B = x_clean.shape[0] # nr of sequence samples in the batch
        B = min(B, Bmax*RC[0]*RC[1])
        assert x_in.shape[-1] % 2 == 0, 'Expecting an even number of coordinates (xy).'
        L = x_in.shape[-1]//2
        xy   = x_clean[:B, t].cpu().numpy().reshape(B, L, 2)
        xy_n = x_in[:B, t].cpu().numpy().reshape(B, L, 2)
        xy_h = x_hat[:B, t].cpu().numpy().reshape(B, L, 2)

        fig, Ax = plt.subplots( RC[0], RC[1], figsize=(5*RC[1],5*RC[0])) # 500x500 px per panel at dpi=100
        with plt.rc_context({'lines.linewidth':1, 'lines.markersize': 3, 'lines.markerfacecolor':'none',
            'lines.markeredgewidth':1}): # lw, mfc, mew, c='0.7'
            for b in range(len(xy)):
                # NOTE: Each seq (b) represents part of a signal curve. The whole curve may be revealed by
                # plotting multiple segments in one axes.
                ax = Ax.flat[b//Bmax]
                first = b%Bmax == 0 # label once per panel
                ax.plot(xy[b,:,0], xy[b,:,1], ':k.', markevery=[0], label='target' if first else None)
                ax.plot(xy_n[b,:,0], xy_n[b,:,1], ':r.', markevery=(0,2), label='input'  if first else None)
                ax.plot(xy_h[b,:,0], xy_h[b,:,1], ':b.', markevery=(0,2), label='output' if first else None)

        for ax in Ax.flat: # style each panel once
            ax.set_aspect('equal')
            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.grid(True)
            if ax.has_data(): ax.legend() # skip empty panels (B < Bmax*RC[0]*RC[1])
            # ax.set_title('plot_recon')

        return fig


    def plot_recon_seq(self, batch: tuple[torch.Tensor, torch.Tensor], dt:int = 4, Bmax:int = 8, RC=(2,2)):
        """Overlay noisy / reconstructed points at every dt-th time step of each sequence.

        Args:
            batch: (x_in[B,T,L*2], x_clean) as returned by SlidingWindowDataset.
            dt:    plot every dt-th time step (x[:, ::dt]).
            Bmax:  nr. of batch items overlaid per panel.
            RC:    (rows, columns) of panels.
        Returns:
            matplotlib Figure — pass to `SummaryWriter.add_figure` for TensorBoard.
        """
        x_in, x_clean = batch # x[B,T,L*xy]
        with torch.no_grad():
            x_hat = self.reconstruct(x_in)

        ## Select up to Bmax sequence samples per panel:
        B = x_clean.shape[0] # nr of sequence samples in the batch
        B = min(B, Bmax*RC[0]*RC[1])
        assert x_in.shape[-1] % 2 == 0, 'Expecting an even number of coordinates (xy).'
        L = x_in.shape[-1]//2
        #> xy   = x_clean[:B,::dt].cpu().numpy().reshape(B,-1, L, 2)
        xy_n = x_in[:B,::dt].cpu().numpy().reshape(B, -1, L, 2)
        xy_h = x_hat[:B,::dt].cpu().numpy().reshape(B,-1, L, 2)

        fig, Ax = plt.subplots( RC[0], RC[1], figsize=(5*RC[1],5*RC[0])) # 500x500 px per panel at dpi=100
        with plt.rc_context({'lines.linewidth':1, 'lines.markersize': 3, 'lines.markerfacecolor':'none', 
            'lines.markeredgewidth':1}): # lw, mfc, mew, c='0.7'
            for b in range(len(xy_n)):
                ax = Ax.flat[b//Bmax]
                for t in range(xy_n.shape[1]):
                    label = (t==0) and (b%Bmax == 0) or None # None if either is false.
                    label = label and 'input'
                    ax.plot(xy_n[b,t,:,0], xy_n[b,t,:,1], ':r', markevery=(0,2), label=label)
                    label = label and 'output'
                    ax.plot(xy_h[b,t,:,0], xy_h[b,t,:,1], ':b', markevery=(0,2), label=label)
                    #> label = label and 'target'
                    #> ax.plot(xy[b,t,:,0], xy[b,t,:,1], ':k', markevery=[0], label=label)

        for ax in Ax.flat: # style each panel once
            ax.set_aspect('equal')
            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.grid(True)
            if ax.has_data(): ax.legend() # skip empty panels (B < Bmax*RC[0]*RC[1])
            # ax.set_title('plot_recon')

        return fig


    def plot_recon_mask(self, batch: tuple[torch.Tensor, torch.Tensor], mask_ratio:float|None = None, Bmax:int|None = 8):
        """Plot input / output / target points (xy) from the first masked patch (t) in each sample sequence.
        Needs mask_ratio or hparams.mask_ratio > 0 to construct a nonzero mask.
        Will not plot the reconstruction of unmasked patches.

        Args:
            batch:      (x_in[B,T,L*2], x_clean) as returned by SlidingWindowDataset.
            mask_ratio: (float > 0) | None -> use self.hparams.mask_ratio
            Bmax:       cap on batch items overlaid (None = all).
        Returns:
            matplotlib Figure — pass to `SummaryWriter.add_figure` for TensorBoard.
        """
        mask_ratio = mask_ratio or self.hparams.mask_ratio
        assert mask_ratio, 'Expecting mask_ratio > 0.'
        x_in, x_clean = batch # x[B,T,L*xy]
        with torch.no_grad():
            x_hat, mask = self(x_in, mask=mask_ratio)
        x_hat = x_hat.reshape(x_clean.shape)

        ## Select B < Bmax samples that have >0 masked patches (t), and each one's first masked time step:
        idx = mask.any(dim=1).nonzero(as_tuple=True)[0] # mask[B,T] -> idx[B]
        if Bmax: idx = idx[:Bmax]
        t0 = mask[idx].float().argmax(dim=1) * self.hparams.patch_size # argmax -> index of 1st True value.
        assert x_in.shape[-1] % 2 == 0, 'Expecting an even number of coordinates (xy).'
        L = x_in.shape[-1]//2
        xy   = x_clean[idx, t0].cpu().numpy().reshape(-1, L, 2)
        xy_n = x_in[idx, t0].cpu().numpy().reshape(-1, L, 2)
        xy_h = x_hat[idx, t0].cpu().numpy().reshape(-1, L, 2)

        fig, ax = plt.subplots(1,1, figsize=(5,5)) # 500x500 px at dpi=100
        with plt.rc_context({'lines.linewidth':1, 'lines.markersize': 3, 'lines.markerfacecolor':'none',
            'lines.markeredgewidth':1}): # lw, mfc, mew, c='0.7'
            for b in range(len(xy)):
                ax.plot(xy[b,:,0], xy[b,:,1], ':k.', markevery=[0], label='target' if b == 0 else None)
                ax.plot(xy_n[b,:,0], xy_n[b,:,1], ':r.', markevery=(0,2), label='input'  if b == 0 else None)
                ax.plot(xy_h[b,:,0], xy_h[b,:,1], ':b.', markevery=(0,2), label='output' if b == 0 else None)
                
        ax.set_aspect('equal')
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.grid(True)
        ax.legend()
        ax.set_title('plot_recon_mask')
        return fig


    def plot_recon_error(self, batch: tuple[torch.Tensor, torch.Tensor], mask_ratio:float|None = None, Bmax:int|None = 8):
        """Plot the per-point Euclidean error |input - target| and |output - target| along the curve,
        at each sample's first masked patch.

        Like `plot_recon_mask`, this forces masking (mask_ratio or hparams.mask_ratio)
        so the error shown is for a *hidden* (masked) patch, not a
        deterministic autoencode pass. Samples with no masked patch are skipped.

        Args:
            batch:      (x_in[B,T,L*2], x_clean) as returned by SlidingWindowDataset.
            mask_ratio: override for self.hparams.mask_ratio (None = use hparams).
            Bmax:       cap on batch items overlaid (None = all).
        Returns:
            matplotlib Figure — pass to `SummaryWriter.add_figure` for TensorBoard.
        """
        x_in, x_clean = batch # x[B,T,L*xy]
        with torch.no_grad():
            x_hat, mask = self(x_in, mask=mask_ratio or self.hparams.mask_ratio)
        x_hat = x_hat.reshape(x_clean.shape)

        ## Select B < Bmax samples that have >=1 masked patch, and each one's first masked time step:
        idx = mask.any(dim=1).nonzero(as_tuple=True)[0]
        if Bmax: idx = idx[:Bmax]
        t0 = mask[idx].float().argmax(dim=1) * self.hparams.patch_size
        assert x_in.shape[-1] % 2 == 0, 'Expecting an even number of coordinates (xy).'
        L = x_in.shape[-1]//2
        xy   = x_clean[idx, t0].reshape(-1, L, 2)
        xy_n = x_in[idx, t0].reshape(-1, L, 2)
        xy_h = x_hat[idx, t0].reshape(-1, L, 2)

        xy_n = torch.linalg.norm(xy_n - xy, dim=-1).cpu().numpy()
        xy_h = torch.linalg.norm(xy_h - xy, dim=-1).cpu().numpy()

        fig, ax = plt.subplots()
        with plt.rc_context({'lines.linewidth':1, 'lines.markersize': 3, 'lines.markerfacecolor':'none', 
            'lines.markeredgewidth':1}): # lw, mfc, mew, c='0.7'
            for b in range(len(xy)):
                ax.plot(xy_n[b,:], ':bo', markevery=[0], label='input'  if b == 0 else None)
                ax.plot(xy_h[b,:], ':ro', markevery=[0], label='output' if b == 0 else None)

        ax.set_ylim(bottom=0)
        ax.set_xlabel('point index along curve')
        ax.set_ylabel('|error| vs. target')
        ax.grid(True)
        ax.legend()
        ax.set_title('plot_recon_error')
        return fig

