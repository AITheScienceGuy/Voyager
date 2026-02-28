#!/usr/bin/env python

import math
import torch
import torch.nn as nn

class GPLRR(nn.Module):
    def __init__(self, x_dim, proj_dim=128, hidden=256, jitter=1e-5):
        super().__init__()
        self.jitter = jitter

        self.proj = nn.Sequential(
            nn.Linear(x_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
        )
        self.mean = nn.Sequential(
            nn.Linear(x_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

        self.log_sigma_f = nn.Parameter(torch.tensor(0.0))
        # ARD: Lengthscale vector (one per projected dimension)
        self.log_ell     = nn.Parameter(torch.zeros(proj_dim))
        self.log_sigma_e = nn.Parameter(torch.tensor(-2.0))

    def mu(self, x):  
        return self.mean(x).squeeze(-1)  

    def _rbf_kernel(self, z):  
        # ARD lengthscales: [P]
        ell = torch.exp(self.log_ell).clamp_min(1e-4)  # avoid ell -> 0
        z_scaled = z / ell  # broadcasts over [B,T,P]
        
        # Fast Batch Matrix Multiplication for squared distances on scaled features
        z_sq = z_scaled.pow(2).sum(dim=-1, keepdim=True)
        dist2 = z_sq + z_sq.transpose(-2, -1) - 2 * torch.bmm(z_scaled, z_scaled.transpose(-2, -1))
        dist2 = dist2.clamp(min=1e-12)  
        
        sigma_f2 = torch.exp(2 * self.log_sigma_f)
        K = sigma_f2 * torch.exp(-0.5 * dist2)
        return K

    def nll(self, x, R_ep, mask=None):  
        """
        x:[B, T, D] latent-action inputs
        R_ep: [B]       window return 
        mask: [B, T]    1.0 for valid timesteps, 0.0 for padded steps
        """
        B, T, _ = x.shape
        x = x.float()
        R_ep = R_ep.float()

        if mask is None:
            mask = torch.ones(B, T, device=x.device)

        mu = self.mu(x)                          #[B,T]
        
        # 1. Masked LOO Algebra (prevents NaN propagation from unconstrained padded states)
        mu_masked = mu * mask
        mu_sum = mu_masked.sum(dim=1, keepdim=True)     # [B,1]
        r_tilde = (R_ep[:, None] - (mu_sum - mu_masked)).detach()  # [B,T]
        y = (r_tilde - mu_masked) * mask  # Target is safely zeroed out for padded steps

        z = self.proj(x).float()    # [B,T,P]
        K = self._rbf_kernel(z)     # [B,T,T]
        
        # 2. Isolate the valid correlations, wipe out pad-to-pad or pad-to-real correlations
        mask_2d = mask.unsqueeze(2) * mask.unsqueeze(1)
        K = K * mask_2d
        
        sigma_e2 = torch.exp(2 * self.log_sigma_e.float())
        I = torch.eye(T, device=x.device).unsqueeze(0).expand(B, T, T)

        # 3. Inject a massive noise diagonal (1e3) to strictly quarantine padded dimensions
        pad_diag = (1.0 - mask).unsqueeze(2) * I * 1.0
        Ksig = K + (sigma_e2 + self.jitter) * I + pad_diag
        
        L = None
        jitters =[0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        for jit in jitters:
            try:
                K_attempt = Ksig + jit * I if jit > 0.0 else Ksig
                L = torch.linalg.cholesky(K_attempt)
                break
            except RuntimeError:
                continue
                
        if L is None:
            Ksig = K + (sigma_e2 + 10.0) * I + pad_diag
            L = torch.linalg.cholesky(Ksig)

        # Solve GP (Padded elements will trivially solve to exactly 0)
        alpha = torch.cholesky_solve(y.unsqueeze(-1), L).squeeze(-1)  # [B,T]

        # Compute valid NLL only
        data_fit = 0.5 * (y * alpha).sum(dim=1)   # [B]
        diag_L = torch.diagonal(L, dim1=-2, dim2=-1)
        half_logdet = (torch.log(diag_L) * mask).sum(dim=1)  # [B]
        
        T_actual = mask.sum(dim=1).clamp(min=1.0)  # Real length of each sequence
        const = 0.5 * T_actual * math.log(2 * math.pi)

        return (data_fit + half_logdet + const).mean()

    @torch.no_grad()
    def dense_reward(self, x):
        return self.mu(x)  # [B,T]
