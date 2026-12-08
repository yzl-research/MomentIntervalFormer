"""MomentIntervalFormer model and continuous-time observed-moment encoder."""

import hashlib
import math
import torch
import torch.nn as nn


class ContinuousTimeEncoding(nn.Module):
    """Sinusoidal continuous-time positional encoding over raw elapsed timestamps."""

    def __init__(self, d_model):
        super().__init__()
        half = d_model // 2
        div = torch.exp(torch.arange(0, half, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1)))
        self.register_buffer("div", div, persistent=False)

    def forward(self, t):
        ang = t.unsqueeze(-1) * self.div.view(*([1] * t.ndim), -1)  # (..., d_model // 2)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class MomentIntervalFormer(nn.Module):
    """Dual-branch continuous-time Transformer and observed-moment channel encoder.

    Branch A encodes value-mask step projections with continuous-time encodings and
    a Pre-Norm Transformer encoder. Branch B computes closed-form per-channel summary
    descriptors exclusively over observed entries (M_{i,c} = 1) in float32, followed by
    gated channel embedding, single-layer channel self-attention, and dual pooling.
    Defaults to compact 9-D observed moments (`mom_dim=9`, matching primary Ours-9D).
    """

    def __init__(
        self,
        d_inp,
        d_stat,
        num_classes=1,
        d_model=64,
        d_c=48,
        n_heads=4,
        n_layers=2,
        dropout=0.2,
        use_moments=True,
        mom_dim=9,
        keep_indices=None,
        use_gate=True,
        use_chan_attn=True,
        use_val_norm=False,
        norm_first=True,
        mask_unobs_attn=False,
        shrink_rho=False,
        branch_b_shuffle_only=False,
        shuf_base_seed=777,
        norm_te_scale=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.use_moments = use_moments
        self.mom_dim = mom_dim
        self.use_gate = use_gate
        self.use_chan_attn = use_chan_attn
        self.use_val_norm = use_val_norm
        self.mask_unobs_attn = mask_unobs_attn
        self.shrink_rho = shrink_rho
        self.branch_b_shuffle_only = bool(branch_b_shuffle_only)
        self.shuf_base_seed = int(shuf_base_seed)
        self.norm_te_scale = float(norm_te_scale) if norm_te_scale is not None else None
        self._perm_cache = {}

        if keep_indices is not None:
            km = torch.zeros(14, dtype=torch.float32)
            for idx in keep_indices:
                km[idx] = 1.0
            self.register_buffer("keep_mask", km, persistent=False)
        else:
            self.keep_mask = None

        self.val_proj = nn.Linear(d_inp * 2, d_model)
        self.val_norm = nn.LayerNorm(d_model) if use_val_norm else None
        self.time_enc = ContinuousTimeEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        if self.use_moments:
            self.mom_proj = nn.Sequential(nn.Linear(mom_dim, d_c), nn.LayerNorm(d_c), nn.GELU())
            self.rel_gate = nn.Linear(mom_dim, d_c) if self.use_gate else None
            self.chan_embed = nn.Parameter(torch.zeros(1, d_inp, d_c))
            self.chan_attn = (
                nn.TransformerEncoderLayer(
                    d_model=d_c,
                    nhead=n_heads,
                    dim_feedforward=d_c * 2,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                if self.use_chan_attn
                else None
            )
            self.chan_norm = nn.LayerNorm(d_c)
            self.chan_pool = nn.Linear(d_c, 1, bias=False)

        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        in_head = d_model + (d_c * 2 if self.use_moments else 0) + (32 if self.has_stat else 0)
        self.head = nn.Sequential(nn.Linear(in_head, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    @staticmethod
    def compute_descriptors(x, m, t, step_valid, shrink_rho=False, return_9d=False):
        """Compute 9-D or 14-D per-channel descriptors over observed entries in float32."""
        dev_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            xf, mf, tf = x.float(), m.float(), t.float()
            bsz, t_len, c_dim = xf.shape
            cnt = mf.sum(dim=1)
            has1 = cnt > 0.5
            has2 = cnt > 1.5
            has3 = cnt > 2.5
            denom = cnt.clamp(min=1.0)

            obs_rate = cnt / float(t_len)
            log_cnt = torch.log1p(cnt) / math.log1p(float(t_len))

            obs_mean = (xf * mf).sum(dim=1) / denom
            diff_x = (xf - obs_mean.unsqueeze(1)) * mf
            var_x = (diff_x ** 2).sum(dim=1) / denom
            obs_std = torch.sqrt(var_x.clamp(min=0.0) + 1e-6) * has1.float()
            obs_min = torch.where(has1, torch.where(mf > 0.5, xf, float("inf")).min(dim=1).values, 0.0)
            obs_max = torch.where(has1, torch.where(mf > 0.5, xf, float("-inf")).max(dim=1).values, 0.0)

            idx = torch.arange(t_len, device=xf.device, dtype=torch.long).view(1, t_len, 1).expand(bsz, t_len, c_dim)
            idx_last = torch.where(mf > 0.5, idx, -1).max(dim=1).values.clamp(min=0)
            idx_first = torch.where(mf > 0.5, idx, t_len).min(dim=1).values.clamp(max=t_len - 1)
            t_exp = tf.unsqueeze(-1).expand(bsz, t_len, c_dim)
            last_val = torch.where(has1, xf.gather(1, idx_last.unsqueeze(1)).squeeze(1), 0.0)

            t_last = t_exp.gather(1, idx_last.unsqueeze(1)).squeeze(1)
            t_first = t_exp.gather(1, idx_first.unsqueeze(1)).squeeze(1)
            t_end = torch.where(step_valid, tf, 0.0).max(dim=1).values.clamp(min=1.0).unsqueeze(1)
            recency = torch.where(has1, (t_end - t_last) / t_end, 1.0).clamp(0.0, 1.0)
            obs_span = torch.where(has2, (t_last - t_first) / t_end, 0.0).clamp(0.0, 1.0)
            if return_9d:
                return torch.stack(
                    [obs_rate, log_cnt, obs_mean, obs_std, obs_min, obs_max, last_val, recency, obs_span],
                    dim=-1,
                )  # (B, C, 9)

            prev_idx = torch.cummax(torch.where(mf > 0.5, idx, -1), dim=1).values
            prev_shift = torch.cat(
                [torch.full((bsz, 1, c_dim), -1, device=xf.device, dtype=torch.long), prev_idx[:, :-1, :]], dim=1
            )
            valid_pair = (mf > 0.5) & (prev_shift >= 0)
            t_prev_obs = t_exp.gather(1, prev_shift.clamp(min=0))
            dt_pair = torch.where(valid_pair, (t_exp - t_prev_obs).clamp(min=0.0), 0.0)
            pair_cnt = valid_pair.float().sum(dim=1).clamp(min=1.0)
            dt_mean_raw = dt_pair.sum(dim=1) / pair_cnt
            dt_var_raw = (((dt_pair - dt_mean_raw.unsqueeze(1)) * valid_pair.float()) ** 2).sum(dim=1) / pair_cnt
            dt_std_raw = torch.sqrt(dt_var_raw.clamp(min=0.0) + 1e-8) * has3.float()

            if shrink_rho:
                mean_dt_norm = torch.where(has2, (dt_mean_raw / t_end).clamp(0.0, 1.0), 0.0)
            else:
                mean_dt_norm = torch.where(has2, (dt_mean_raw / t_end).clamp(0.0, 1.0), 1.0)
            std_dt_norm = torch.where(has3, (dt_std_raw / t_end).clamp(0.0, 1.0), 0.0)
            burstiness = torch.where(
                has3, (dt_std_raw - dt_mean_raw) / (dt_std_raw + dt_mean_raw + 1e-6), 0.0
            ).clamp(-1.0, 1.0)

            t_mean_c = (t_exp * mf).sum(dim=1) / denom
            diff_t = (t_exp - t_mean_c.unsqueeze(1)) * mf
            cov_tx = (diff_t * diff_x).sum(dim=1)
            denom_tx = torch.sqrt((diff_t ** 2).sum(dim=1) * (diff_x ** 2).sum(dim=1)).clamp(min=1e-6)
            rho_raw = (cov_tx / denom_tx).clamp(-1.0, 1.0)
            if shrink_rho:
                shrink = (cnt - 2.0).clamp(min=0.0) / denom
                rho_tx = torch.where(has3, rho_raw * shrink, 0.0)
            else:
                rho_tx = torch.where(has2, rho_raw, 0.0)

            t_mid = 0.5 * (t_first + t_last).unsqueeze(1)
            m_early = mf * (t_exp <= t_mid).float()
            m_late = mf * (t_exp > t_mid).float()
            has_both = (m_early.sum(dim=1) > 0.5) & (m_late.sum(dim=1) > 0.5)
            mu_early = (xf * m_early).sum(dim=1) / m_early.sum(dim=1).clamp(min=1.0)
            mu_late = (xf * m_late).sum(dim=1) / m_late.sum(dim=1).clamp(min=1.0)
            half_shift = torch.where(has_both, torch.tanh(0.5 * (mu_late - mu_early)), 0.0)

            return torch.stack(
                [
                    obs_rate,
                    log_cnt,
                    obs_mean,
                    obs_std,
                    obs_min,
                    obs_max,
                    last_val,
                    recency,
                    obs_span,
                    mean_dt_norm,
                    std_dt_norm,
                    burstiness,
                    rho_tx,
                    half_shift,
                ],
                dim=-1,
            )  # (B, C, 14)

    def _get_perm_row(self, x_row, m_row, t_row, sv_row, sample_idx=None):
        nz = torch.nonzero(sv_row, as_tuple=False)
        last_step = int(nz[-1].item()) if nz.numel() > 0 else 0
        t_len = int(x_row.size(0))
        if last_step <= 1:
            return torch.arange(t_len, dtype=torch.long)

        if sample_idx is not None:
            key = ("idx", int(sample_idx), last_step)
        else:
            h = hashlib.blake2b(digest_size=16)
            for arr in (x_row, m_row, t_row):
                h.update(arr[: last_step + 1].detach().cpu().contiguous().float().numpy().tobytes())
            key = ("hash", last_step, h.digest())

        cached = self._perm_cache.get(key)
        if cached is not None:
            return cached

        digest_seed = int.from_bytes(
            hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        seed = (self.shuf_base_seed * 1315423911 ^ digest_seed) & 0x7FFFFFFF
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        perm_head = torch.randperm(last_step + 1, generator=gen, dtype=torch.long)
        perm_full = torch.arange(t_len, dtype=torch.long)
        perm_full[: last_step + 1] = perm_head
        if len(self._perm_cache) < 20000:
            self._perm_cache[key] = perm_full
        return perm_full

    def _permute_for_branch_b(self, x, m, t, sv):
        perms = torch.stack(
            [self._get_perm_row(x[i], m[i], t[i], sv[i]) for i in range(x.size(0))],
            dim=0,
        ).to(x.device)
        idx_exp = perms.unsqueeze(-1).expand(-1, -1, x.size(-1))
        x_b = torch.gather(x, 1, idx_exp)
        m_b = torch.gather(m, 1, idx_exp)
        sv_b = m_b.sum(dim=-1) > 0
        if (~sv_b.any(dim=-1)).any():
            sv_b = sv_b.clone()
            sv_b[~sv_b.any(dim=-1), 0] = True
        return x_b, m_b, sv_b

    def forward(self, x, m, t, s, return_attn=False, return_unobs_mass=False):
        sv = m.sum(dim=-1) > 0
        if (~sv.any(dim=-1)).any():
            sv = sv.clone()
            sv[~sv.any(dim=-1), 0] = True

        vp = self.val_proj(torch.cat([x, m], dim=-1))  # (B, T, d_model)
        if self.val_norm is not None:
            vp = self.val_norm(vp)
        if self.norm_te_scale is not None:
            t_valid = torch.where(sv, t.float(), torch.zeros_like(t, dtype=torch.float32))
            t_end = t_valid.max(dim=1).values.clamp(min=1.0).unsqueeze(1)
            t_te = (t.float() / t_end) * float(self.norm_te_scale)
            te = self.time_enc(t_te).to(vp.dtype)
        else:
            te = self.time_enc(t).to(vp.dtype)
        h = self.drop(vp + te)
        h = self.norm(self.encoder(h, src_key_padding_mask=~sv))  # (B, T, d_model)
        w = sv.unsqueeze(-1).to(h.dtype)
        h_temp = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)  # (B, d_model)
        feats = [h_temp]
        cw = None
        unobs_mass = None

        if self.use_moments:
            if self.branch_b_shuffle_only:
                x_b, m_b, sv_b = self._permute_for_branch_b(x, m, t, sv)
            else:
                x_b, m_b, sv_b = x, m, sv

            desc = self.compute_descriptors(
                x_b, m_b, t, sv_b, shrink_rho=self.shrink_rho, return_9d=(self.mom_dim == 9)
            )
            if self.mom_dim != 9 and self.keep_mask is not None:
                desc = desc * self.keep_mask.view(1, 1, 14)
            desc = desc.to(h.dtype)
            zc = self.mom_proj(desc) + self.chan_embed
            if self.use_gate:
                zc = zc * torch.sigmoid(self.rel_gate(desc))
            if self.use_chan_attn:
                zc = self.chan_norm(self.chan_attn(zc))
            else:
                zc = self.chan_norm(zc)

            obs_mask_c = m_b.sum(dim=1) > 0.5
            attn_logits = self.chan_pool(zc).float()
            if self.mask_unobs_attn:
                safe_obs = obs_mask_c.clone()
                empty = ~safe_obs.any(dim=1)
                if empty.any():
                    safe_obs[empty, 0] = True
                attn_logits = attn_logits.masked_fill(~safe_obs.unsqueeze(-1), -1e9)
            cw = torch.softmax(attn_logits, dim=1).to(zc.dtype)
            if return_unobs_mass:
                unobs_mass = (cw.squeeze(-1) * (~obs_mask_c).float()).sum(dim=1)
            h_attn = (zc * cw).sum(dim=1)  # (B, d_c)
            obs_c = obs_mask_c.unsqueeze(-1).to(zc.dtype)
            h_mean = (zc * obs_c).sum(dim=1) / obs_c.sum(dim=1).clamp(min=1.0)  # (B, d_c)
            feats.extend([h_attn, h_mean])

        if self.has_stat:
            feats.append(self.stat_proj(s))
        out = self.head(torch.cat(feats, dim=-1))
        logits = out.squeeze(-1) if self.num_classes == 1 else out
        if return_attn:
            return logits, cw
        if return_unobs_mass:
            return logits, unobs_mass
        return logits
