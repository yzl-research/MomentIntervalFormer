"""Capacity-matched IMTS baseline re-implementations without sequence truncation."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ContinuousTimeEncoding


class SeFTFullModel(nn.Module):
    """DeepSet context + multi-head set attention over 100% of observed tuples (Horn et al., ICML 2020)."""

    def __init__(self, d_inp, d_stat, num_classes=1, d_pe=16, d_set=84, n_heads=4, dropout=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.n_heads = n_heads
        self.time_enc = ContinuousTimeEncoding(d_pe)
        self.var_emb = nn.Embedding(d_inp, d_pe)
        self.phi = nn.Sequential(
            nn.Linear(d_pe * 2 + 1, d_set), nn.LayerNorm(d_set), nn.GELU(), nn.Linear(d_set, d_set), nn.GELU()
        )
        self.psi = nn.Sequential(
            nn.Linear(d_pe * 2 + 1, d_set), nn.LayerNorm(d_set), nn.GELU(), nn.Linear(d_set, d_set), nn.GELU()
        )
        self.attn_net = nn.Sequential(nn.Linear(d_set * 2, d_set), nn.Tanh(), nn.Linear(d_set, n_heads))
        self.val_heads = nn.Linear(d_set, d_set * n_heads)
        self.out_proj = nn.Sequential(
            nn.Linear(d_set * n_heads, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout)
        )
        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        in_dim = 64 + (32 if self.has_stat else 0)
        self.head = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x, m, t, s):
        dev_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            xf, mf, tf = x.float(), m.float(), t.float()
            bsz, t_len, c_dim = xf.shape
            m_flat = mf.reshape(bsz, t_len * c_dim)
            x_flat = xf.reshape(bsz, t_len * c_dim)
            k_max = max(int((m_flat > 0.5).sum(dim=1).max().item()), 1)
            _, top_idx = (m_flat > 0.5).float().topk(k_max, dim=1)
            tok_m = m_flat.gather(1, top_idx)
            has_any = tok_m.sum(dim=1, keepdim=True) > 0.5
            tok_m = torch.where(has_any, tok_m, torch.ones_like(tok_m))
            tok_v = x_flat.gather(1, top_idx).unsqueeze(-1)
            t_idx = top_idx // c_dim
            c_idx = top_idx % c_dim
            tok_t = tf.gather(1, t_idx)
            inp = torch.cat([self.time_enc(tok_t), self.var_emb(c_idx), tok_v], dim=-1)
            h_phi = self.phi(inp)
            w_m = tok_m.unsqueeze(-1)
            f_prime = (h_phi * w_m).sum(dim=1, keepdim=True) / w_m.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_psi = self.psi(inp)
            cat_ctx = torch.cat([f_prime.expand(-1, k_max, -1), h_psi], dim=-1)
            a_logits = self.attn_net(cat_ctx).masked_fill(tok_m.unsqueeze(-1) < 0.5, -1e9)
            a_w = torch.softmax(a_logits, dim=1)
            vh = self.val_heads(h_psi).view(bsz, k_max, self.n_heads, -1)
            pooled = (vh * a_w.unsqueeze(-1)).sum(dim=1).reshape(bsz, -1)
            h_seft = self.out_proj(pooled)
            feats = [h_seft]
            if self.has_stat:
                feats.append(self.stat_proj(s.float()))
            out = self.head(torch.cat(feats, dim=-1))
            return out.squeeze(-1) if self.num_classes == 1 else out


class RaindropFullModel(nn.Module):
    """Dynamic inter-sensor graph message passing over full sequence length (Zhang et al., ICLR 2022)."""

    def __init__(self, d_inp, d_stat, num_classes=1, d_ob=64, dropout=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.d_inp = d_inp
        self.d_ob = d_ob
        self.R_w = nn.Parameter(torch.randn(1, 1, d_inp, d_ob // 2) * 0.1)
        self.R_b = nn.Parameter(torch.zeros(1, 1, d_inp, d_ob // 2))
        self.t_enc = ContinuousTimeEncoding(d_ob // 2)
        self.sensor_emb = nn.Parameter(torch.randn(d_inp, d_ob) * 0.05)
        self.edge_prior = nn.Parameter(torch.eye(d_inp) * 0.5 + 0.1)
        self.msg_q = nn.Linear(d_ob, d_ob)
        self.msg_k = nn.Linear(d_ob, d_ob)
        self.msg_v = nn.Linear(d_ob, d_ob)
        self.gnn_norm = nn.LayerNorm(d_ob)
        self.temp_attn = nn.TransformerEncoderLayer(
            d_model=d_ob,
            nhead=4,
            dim_feedforward=d_ob * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.sensor_fuse = nn.TransformerEncoderLayer(
            d_model=d_ob,
            nhead=4,
            dim_feedforward=d_ob * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.drop = nn.Dropout(dropout)
        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        in_dim = d_ob * 2 + (32 if self.has_stat else 0)
        self.head = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x, m, t, s):
        dev_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            xf, mf, tf = x.float(), m.float(), t.float()
            bsz, t_len, c_dim = xf.shape
            v_emb = F.gelu(xf.unsqueeze(-1) * self.R_w + self.R_b)
            t_emb = self.t_enc(tf).unsqueeze(2).expand(bsz, t_len, c_dim, -1)
            h = torch.cat([v_emb, t_emb], dim=-1) + self.sensor_emb.view(1, 1, c_dim, self.d_ob)

            hs = h.reshape(bsz * t_len, c_dim, self.d_ob)
            q, k, v = self.msg_q(hs), self.msg_k(hs), F.gelu(self.msg_v(hs))
            scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_ob) + self.edge_prior.unsqueeze(0)
            src_m = mf.reshape(bsz * t_len, 1, c_dim) > 0.5
            scores = scores.masked_fill(~src_m, -1e9)
            k_keep = max(c_dim // 2, 2)
            topk_vals = scores.topk(k_keep, dim=-1).values[:, :, -1:]
            scores = scores.masked_fill(scores < topk_vals, -1e9)
            attn = torch.softmax(scores, dim=-1) * src_m.float()
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            hs = self.gnn_norm(hs + torch.bmm(attn, v)).reshape(bsz, t_len, c_dim, self.d_ob)

            hc_flat = hs.permute(0, 2, 1, 3).reshape(bsz * c_dim, t_len, self.d_ob)
            if t_len >= 200 and bsz * c_dim > 512:
                chunks = [self.temp_attn(hc_flat[i : i + 512]) for i in range(0, bsz * c_dim, 512)]
                hc = torch.cat(chunks, dim=0).reshape(bsz, c_dim, t_len, self.d_ob)
            else:
                hc = self.temp_attn(hc_flat).reshape(bsz, c_dim, t_len, self.d_ob)
            step_act = (mf.sum(dim=-1) > 0).unsqueeze(1).unsqueeze(-1).float()
            z_sens = (hc * step_act).sum(dim=2) / step_act.sum(dim=2).clamp(min=1.0)
            z_sens = self.sensor_fuse(z_sens)
            h_mean = z_sens.mean(dim=1)
            h_max = z_sens.max(dim=1).values
            feats = [self.drop(h_mean), self.drop(h_max)]
            if self.has_stat:
                feats.append(self.stat_proj(s.float()))
            out = self.head(torch.cat(feats, dim=-1))
            return out.squeeze(-1) if self.num_classes == 1 else out


class WarpformerFullModel(nn.Module):
    """Cumulative monotonic warping + doubly self-attention over full sequence length (Zhang et al., KDD 2023)."""

    def __init__(self, d_inp, d_stat, num_classes=1, d_w=52, K1=16, K2=8, dropout=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.d_inp = d_inp
        self.d_w = d_w
        self.K1, self.K2 = K1, K2
        self.obs_enc = nn.Linear(2, d_w)
        self.t_enc = ContinuousTimeEncoding(d_w)
        self.chan_emb = nn.Parameter(torch.randn(1, 1, d_inp, d_w) * 0.02)
        self.speed_net = nn.Sequential(nn.Linear(d_inp * 2, 32), nn.GELU(), nn.Linear(32, 1))
        self.tau_log_bw = nn.Parameter(torch.tensor(2.5))
        self.s1_temp = nn.TransformerEncoderLayer(
            d_model=d_w, nhead=4, dim_feedforward=d_w * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.s1_chan = nn.TransformerEncoderLayer(
            d_model=d_w, nhead=4, dim_feedforward=d_w * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.s2_temp = nn.TransformerEncoderLayer(
            d_model=d_w, nhead=4, dim_feedforward=d_w * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.s2_chan = nn.TransformerEncoderLayer(
            d_model=d_w, nhead=4, dim_feedforward=d_w * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(d_w)
        self.drop = nn.Dropout(dropout)
        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        in_dim = d_w * 2 + (32 if self.has_stat else 0)
        self.head = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def _warp_4d(self, h4d, tau, sv, k_grid):
        grid = torch.linspace(0.0, 1.0, k_grid, device=h4d.device, dtype=torch.float32).view(1, k_grid, 1)
        bw = torch.exp(self.tau_log_bw).clamp(1.0, 50.0) * k_grid
        dist2 = (grid - tau.unsqueeze(1)) ** 2
        logits = (-bw * dist2).masked_fill(~sv.unsqueeze(1), -1e9)
        w = torch.softmax(logits, dim=-1)
        return torch.einsum("bkt,btcd->bkcd", w, h4d)

    def _doubly_attn(self, z, temp_layer, chan_layer):
        bsz, k_grid, c_dim, d_dim = z.shape
        zt = temp_layer(z.permute(0, 2, 1, 3).reshape(bsz * c_dim, k_grid, d_dim)).reshape(
            bsz, c_dim, k_grid, d_dim
        ).permute(0, 2, 1, 3)
        zc = chan_layer(zt.reshape(bsz * k_grid, c_dim, d_dim)).reshape(bsz, k_grid, c_dim, d_dim)
        return self.norm(zc)

    def forward(self, x, m, t, s):
        dev_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            xf, mf, tf = x.float(), m.float(), t.float()
            sv = mf.sum(dim=-1) > 0
            if (~sv.any(dim=-1)).any():
                sv = sv.clone()
                sv[~sv.any(dim=-1), 0] = True
            dt_speed = F.softplus(self.speed_net(torch.cat([xf, mf], dim=-1)).squeeze(-1)) * sv.float()
            cum_tau = torch.cumsum(dt_speed, dim=1)
            tau = cum_tau / cum_tau[:, -1:].clamp(min=1e-6)
            h4d = F.gelu(self.obs_enc(torch.stack([xf, mf], dim=-1)) + self.t_enc(tf).unsqueeze(2) + self.chan_emb)
            z1 = self._doubly_attn(self._warp_4d(h4d, tau, sv, self.K1), self.s1_temp, self.s1_chan)
            z2 = self._doubly_attn(self._warp_4d(h4d, tau, sv, self.K2), self.s2_temp, self.s2_chan)
            feats = [self.drop(z1.mean(dim=(1, 2))), self.drop(z2.mean(dim=(1, 2)))]
            if self.has_stat:
                feats.append(self.stat_proj(s.float()))
            out = self.head(torch.cat(feats, dim=-1))
            return out.squeeze(-1) if self.num_classes == 1 else out


class tPatchGNNFullModel(nn.Module):
    """Transformable patching with intra-patch attention and inter-series attention (Zhang et al., ICML 2024)."""

    def __init__(self, d_inp, d_stat, num_classes=1, n_patches=10, d_p=72, dropout=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.n_patches = n_patches
        self.d_p = d_p
        self.pt_enc = nn.Sequential(nn.Linear(2 + 16, d_p), nn.GELU())
        self.pt_te = ContinuousTimeEncoding(16)
        self.pt_score = nn.Linear(d_p, 1)
        self.chan_emb = nn.Parameter(torch.randn(1, 1, d_inp, d_p) * 0.02)
        self.temp_tf = nn.TransformerEncoderLayer(
            d_model=d_p, nhead=4, dim_feedforward=d_p * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.gnn_layer = nn.TransformerEncoderLayer(
            d_model=d_p, nhead=4, dim_feedforward=d_p * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(d_p)
        self.drop = nn.Dropout(dropout)
        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        in_dim = d_p * 2 + (32 if self.has_stat else 0)
        self.head = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x, m, t, s):
        dev_type = "cuda" if x.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            xf, mf, tf = x.float(), m.float(), t.float()
            bsz, t_len, c_dim = xf.shape
            n_pat = self.n_patches
            sv = mf.sum(dim=-1) > 0
            t_max = torch.where(sv, tf, 0.0).max(dim=1, keepdim=True).values.clamp(min=1.0)
            t_norm = (tf / t_max).clamp(0.0, 0.9999)
            p_idx = (t_norm * n_pat).long()
            te = self.pt_te(t_norm).unsqueeze(2).expand(bsz, t_len, c_dim, 16)
            pt_h = self.pt_enc(torch.cat([xf.unsqueeze(-1), mf.unsqueeze(-1), te], dim=-1))
            pt_a = self.pt_score(pt_h).squeeze(-1)
            p_oh = F.one_hot(p_idx, num_classes=n_pat).bool()
            in_p = p_oh.unsqueeze(-1) & (mf.unsqueeze(2) > 0.5)
            scores_p = pt_a.unsqueeze(2).expand(bsz, t_len, n_pat, c_dim).masked_fill(~in_p, -1e9)
            w_p = torch.softmax(scores_p, dim=1) * in_p.float()
            hp = torch.einsum("btpc,btcd->bpcd", w_p, pt_h) + self.chan_emb
            ht = (
                self.temp_tf(hp.permute(0, 2, 1, 3).reshape(bsz * c_dim, n_pat, self.d_p))
                .reshape(bsz, c_dim, n_pat, self.d_p)
                .permute(0, 2, 1, 3)
            )
            hg = self.norm(self.gnn_layer(ht.reshape(bsz * n_pat, c_dim, self.d_p))).reshape(bsz, n_pat, c_dim, self.d_p)
            has_pc = in_p.any(dim=1).float().unsqueeze(-1)
            h_obs = (hg * has_pc).sum(dim=(1, 2)) / has_pc.sum(dim=(1, 2)).clamp(min=1.0)
            h_all = hg.mean(dim=(1, 2))
            feats = [self.drop(h_obs), self.drop(h_all)]
            if self.has_stat:
                feats.append(self.stat_proj(s.float()))
            out = self.head(torch.cat(feats, dim=-1))
            return out.squeeze(-1) if self.num_classes == 1 else out


class TimeCHEATLite(nn.Module):
    """Compact TimeCHEAT adaptation combining CI temporal patches and CD channel harmony (Liu et al., AAAI 2025)."""

    def __init__(self, d_inp, d_stat, num_classes=1, d_model=56, n_patches=8, dropout=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.d_inp = d_inp
        self.n_patches = n_patches
        self.obs_enc = nn.Linear(2, d_model)
        self.t_enc = ContinuousTimeEncoding(d_model)
        self.patch_q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.chan_emb = nn.Parameter(torch.randn(1, d_inp, 1, d_model) * 0.02)
        self.ci_attn = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True, norm_first=True
        )
        self.cd_attn = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True, norm_first=True
        )
        self.harmony_gate = nn.Linear(d_model * 2, d_model)
        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + (32 if self.has_stat else 0), 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )

    def forward(self, x, m, t, s):
        bsz, t_len, c_dim = x.shape
        t_end = t.max(dim=1).values.clamp(min=1.0).view(bsz, 1, 1, 1)
        t_norm = t.unsqueeze(-1).expand(bsz, t_len, c_dim).unsqueeze(-1) / t_end
        tok = self.obs_enc(torch.stack([x, m], dim=-1)) + self.t_enc(t_norm.squeeze(-1))
        p_cnt = self.n_patches
        seg = max(t_len // p_cnt, 1)
        used = seg * p_cnt
        tok_p = tok[:, :used].view(bsz, p_cnt, seg, c_dim, -1).permute(0, 3, 1, 2, 4)
        m_p = m[:, :used].view(bsz, p_cnt, seg, c_dim).permute(0, 3, 1, 2)
        scores = (tok_p * self.patch_q.view(1, 1, 1, 1, -1)).sum(dim=-1) / math.sqrt(tok.shape[-1])
        scores = scores.masked_fill(m_p < 0.5, -1e4)
        w = torch.softmax(scores, dim=-1) * (m_p.sum(dim=-1, keepdim=True) > 0).to(scores.dtype)
        hp = (tok_p * w.unsqueeze(-1)).sum(dim=3) + self.chan_emb
        ci = self.ci_attn(hp.reshape(bsz * c_dim, p_cnt, -1)).view(bsz, c_dim, p_cnt, -1).mean(dim=2)
        cd = self.cd_attn(ci)
        gate = torch.sigmoid(self.harmony_gate(torch.cat([ci, cd], dim=-1)))
        fused = (gate * ci + (1.0 - gate) * cd).mean(dim=1)
        feats = [fused, self.stat_proj(s)] if self.has_stat else [fused]
        out = self.head(torch.cat(feats, dim=-1))
        return out.squeeze(-1) if self.num_classes == 1 else out


class HiPatchLite(nn.Module):
    """Compact hierarchical intra-patch and inter-channel graph encoder (Luo et al., ICML 2025)."""

    def __init__(self, d_inp, d_stat, num_classes=1, d_model=56, fine_patches=12, dropout=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.has_stat = d_stat > 0
        self.fine_patches = fine_patches
        self.obs_enc = nn.Linear(2, d_model)
        self.t_enc = ContinuousTimeEncoding(d_model)
        self.chan_emb = nn.Parameter(torch.randn(1, d_inp, 1, d_model) * 0.02)
        self.intra_attn = nn.Linear(d_model, 1)
        self.fine_gnn = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True, norm_first=True
        )
        self.coarse_proj = nn.Linear(d_model, d_model)
        self.coarse_gnn = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True, norm_first=True
        )
        self.stat_proj = (
            nn.Sequential(nn.Linear(d_stat, 32), nn.GELU(), nn.Dropout(dropout)) if self.has_stat else None
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + (32 if self.has_stat else 0), 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )

    def forward(self, x, m, t, s):
        bsz, t_len, c_dim = x.shape
        tok = self.obs_enc(torch.stack([x, m], dim=-1)) + self.t_enc(t).unsqueeze(2)
        p_fine = self.fine_patches
        seg = max(t_len // p_fine, 1)
        used = seg * p_fine
        tok_p = tok[:, :used].view(bsz, p_fine, seg, c_dim, -1).permute(0, 1, 3, 2, 4)
        m_p = m[:, :used].view(bsz, p_fine, seg, c_dim).permute(0, 1, 3, 2)
        w = torch.softmax(self.intra_attn(tok_p).squeeze(-1).masked_fill(m_p < 0.5, -1e4), dim=-1)
        hp_fine = (tok_p * w.unsqueeze(-1)).sum(dim=3) + self.chan_emb.permute(0, 2, 1, 3)
        g_fine = self.fine_gnn(hp_fine.reshape(bsz * p_fine, c_dim, -1)).view(bsz, p_fine, c_dim, -1)
        rep_fine = g_fine.mean(dim=(1, 2))
        hp_coarse = F.gelu(self.coarse_proj(g_fine.view(bsz, p_fine // 2, 2, c_dim, -1).mean(dim=2)))
        g_coarse = self.coarse_gnn(hp_coarse.reshape(bsz * (p_fine // 2), c_dim, -1)).view(bsz, p_fine // 2, c_dim, -1)
        rep_coarse = g_coarse.mean(dim=(1, 2))
        feats = [rep_fine, rep_coarse, self.stat_proj(s)] if self.has_stat else [rep_fine, rep_coarse]
        out = self.head(torch.cat(feats, dim=-1))
        return out.squeeze(-1) if self.num_classes == 1 else out
