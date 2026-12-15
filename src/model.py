import torch, torch.nn as nn, torch.nn.functional as F


def enc(cin, ch, strides, d):
    layers, c = [], cin
    for co, s in zip(ch, strides):
        layers += [nn.Conv1d(c, co, 7, stride=s, padding=3), nn.BatchNorm1d(co), nn.ReLU()]
        c = co
    layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, d)]
    return nn.Sequential(*layers)


class WristNet(nn.Module):
    """Per-modality encoders for BVP, EDA, TEMP (gated) and ACC (context).

    fusion='concat': concatenate embeddings (absent ones are zero vectors).
    fusion='gated' : quality-gated attention over BVP/EDA/TEMP tokens, with
                     score = learned relevance + log(SQI) and -inf for absent
                     sensors; the fused vector is joined with the ACC context.
    """

    def __init__(self, fusion="gated", d=32, use_sqi=True, n_ctx=3):
        super().__init__()
        self.fusion, self.use_sqi = fusion, use_sqi
        self.e_bvp = enc(1, [16, 24, 32], [4, 4, 2], d)
        self.e_eda = enc(2, [16, 24], [2, 2], d)
        self.e_tmp = enc(1, [8, 16], [2, 2], d)
        self.e_acc = enc(3, [16, 24, 32], [4, 4, 2], d)
        self.mod_emb = nn.Parameter(torch.zeros(3, d))
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        fin = 4 * d if fusion == "concat" else 2 * d
        self.head = nn.Sequential(nn.Linear(fin, 32), nn.ReLU(), nn.Dropout(0.2))
        self.out = nn.Linear(32, 1)
        self.aux = nn.Linear(32, n_ctx)

    def forward(self, bvp, eda, tmp, acc, avail, q):
        z = [self.e_bvp(bvp), self.e_eda(eda), self.e_tmp(tmp)]
        za = self.e_acc(acc)
        z = torch.stack(z, 1) * avail.unsqueeze(-1)  # (B,3,d)
        if self.fusion == "concat":
            h = torch.cat([z.flatten(1), za], 1)
            w = None
        else:
            s = self.score(z + self.mod_emb).squeeze(-1)
            if self.use_sqi:
                s = s + torch.log(q.clamp_min(1e-3))
            s = s.masked_fill(avail < 0.5, -1e4)
            w = torch.softmax(s, 1)
            none = (avail.sum(1, keepdim=True) < 0.5).float()
            h = torch.cat([(w.unsqueeze(-1) * z).sum(1) * (1 - none), za], 1)
        h = self.head(h)
        return self.out(h).squeeze(-1), self.aux(h), w


class FeatNet(nn.Module):
    """Lightweight variant: each sensor's handcrafted features form one token
    (BVP 6, EDA 6, TEMP 3); ACC features (3) are the motion context."""

    SPLITS = [(0, 6), (6, 12), (12, 15)]
    ACC = (15, 18)

    def __init__(self, fusion="gated", d=16, use_sqi=True, n_ctx=3):
        super().__init__()
        self.fusion, self.use_sqi = fusion, use_sqi
        mk = lambda n: nn.Sequential(nn.Linear(n, d), nn.ReLU(), nn.Linear(d, d))
        self.enc = nn.ModuleList([mk(b - a) for a, b in self.SPLITS])
        self.e_acc = mk(3)
        self.mod_emb = nn.Parameter(torch.zeros(3, d))
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        fin = 4 * d if fusion in ("concat", "qgate") else 2 * d
        self.gate = nn.Sequential(nn.Linear(2 * d + 1, d), nn.ReLU(), nn.Linear(d, 1))
        self.head = nn.Sequential(nn.Linear(fin, 32), nn.ReLU(), nn.Dropout(0.2))
        self.out = nn.Linear(32, 1)
        self.aux = nn.Linear(32, n_ctx)

    def forward(self, f, avail, q):
        z = torch.stack([e(f[:, a:b]) for e, (a, b) in zip(self.enc, self.SPLITS)], 1)
        z = z * avail.unsqueeze(-1)
        za = self.e_acc(f[:, self.ACC[0]:self.ACC[1]])
        if self.fusion == "concat":
            h, w = torch.cat([z.flatten(1), za], 1), None
        elif self.fusion == "qgate":
            # per-sensor gate in [0,1]: learned reliability from the token, its
            # SQI and the motion context; absent sensors are forced to 0.
            qq = q if self.use_sqi else torch.ones_like(q)
            gin = torch.cat([z, qq.unsqueeze(-1), za.unsqueeze(1).expand(-1, 3, -1)], -1)
            w = torch.sigmoid(self.gate(gin).squeeze(-1)) * avail
            if self.use_sqi:
                w = w * qq.clamp(0, 1) ** 0.5
            h = torch.cat([(w.unsqueeze(-1) * z).flatten(1), za], 1)
        else:
            s = self.score(z + self.mod_emb).squeeze(-1)
            if self.use_sqi:
                s = s + torch.log(q.clamp_min(1e-3))
            s = s.masked_fill(avail < 0.5, -1e4)
            w = torch.softmax(s, 1)
            none = (avail.sum(1, keepdim=True) < 0.5).float()
            h = torch.cat([(w.unsqueeze(-1) * z).sum(1) * (1 - none), za], 1)
        h = self.head(h)
        return self.out(h).squeeze(-1), self.aux(h), w
