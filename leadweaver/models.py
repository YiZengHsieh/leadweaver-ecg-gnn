"""LeadWeaver and the baselines of Table II."""
import torch
from torch import nn

from .graph import N_LEADS, Adjacency, masked_normalised
from .layers import ChebConv, GCNConv, MaskedGAT, MaskedReadout


def conv_bn(cin, cout, k, s=1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm1d(cout),
                         nn.ReLU(inplace=True))


class TemporalEncoder(nn.Module):
    """Four conv layers with BN/ReLU, two max-pools and GAP (stride-4 stem for records)."""

    def __init__(self, cin=1, d=48, record=False, width=(16, 32, 48)):
        super().__init__()
        c1, c2, c3 = width
        self.net = nn.Sequential(
            conv_bn(cin, c1, 7, 4 if record else 1), conv_bn(c1, c2, 5), nn.MaxPool1d(2),
            conv_bn(c2, c3, 5), nn.MaxPool1d(2), conv_bn(c3, d, 3), nn.AdaptiveAvgPool1d(1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LeadWeaver(nn.Module):
    """Shared per-lead encoder -> masked hybrid-graph Cheb + GAT -> masked readout.

    graph in {'cheb+gat', 'cheb', 'gat', 'gcn'}; adj in {'hybrid','phys','learned','uniform','identity'}.
    """

    def __init__(self, d=48, n_rr=3, record=False, graph="cheb+gat", adj="hybrid", K=3, heads=4):
        super().__init__()
        self.encoder = TemporalEncoder(1, d, record)
        self.lead_emb = nn.Parameter(torch.randn(N_LEADS, d) * 0.02)
        self.missing = nn.Parameter(torch.zeros(d))
        self.adj = Adjacency(adj)
        layers = []
        if graph in ("cheb+gat", "cheb"):
            layers.append(("cheb", ChebConv(d, K)))
        if graph == "gcn":
            layers.append(("gcn", GCNConv(d)))
        if graph in ("cheb+gat", "gat"):
            layers.append(("gat", MaskedGAT(d, heads)))
        self.layer_kinds = [k for k, _ in layers]
        self.layers = nn.ModuleList([l for _, l in layers])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in layers])
        self.readout = MaskedReadout(d)
        self.head = nn.Sequential(nn.Linear(2 * d + n_rr, 32), nn.ReLU(), nn.Linear(32, 1))
        self.n_rr = n_rr

    def embed(self, x, m):
        B, N, T = x.shape
        h = self.encoder(x.reshape(B * N, 1, T)).view(B, N, -1)
        mf = m.float()[..., None]
        return mf * h + (1 - mf) * self.missing + self.lead_emb

    def forward(self, x, m, r=None):
        x = x * m[..., None].float()
        H = self.embed(x, m)
        A_hat = masked_normalised(self.adj(), m)
        for kind, layer, ln in zip(self.layer_kinds, self.layers, self.norms):
            out = layer(H, A_hat, m) if kind == "gat" else layer(H, A_hat)
            H = ln(H + torch.relu(out))
        g = self.readout(H, m)
        if self.n_rr:
            g = torch.cat([g, r], -1)
        return self.head(g).squeeze(-1)


class EarlyFusionCNN(nn.Module):
    """Leads stacked as input channels; missing leads are zero channels."""

    def __init__(self, n_rr=3, record=False, d=48):
        super().__init__()
        self.encoder = TemporalEncoder(N_LEADS, d, record, width=(32, 48, 48))
        self.head = nn.Sequential(nn.Linear(d + n_rr, 32), nn.ReLU(), nn.Linear(32, 1))
        self.n_rr = n_rr

    def forward(self, x, m, r=None):
        g = self.encoder(x * m[..., None].float())
        if self.n_rr:
            g = torch.cat([g, r], -1)
        return self.head(g).squeeze(-1)


class LateFusionCNN(nn.Module):
    """Shared per-lead CNN; logits averaged over available leads."""

    def __init__(self, n_rr=3, record=False, d=48):
        super().__init__()
        self.encoder = TemporalEncoder(1, d, record)
        self.head = nn.Sequential(nn.Linear(d + n_rr, 32), nn.ReLU(), nn.Linear(32, 1))
        self.n_rr = n_rr

    def forward(self, x, m, r=None):
        B, N, T = x.shape
        h = self.encoder(x.reshape(B * N, 1, T)).view(B, N, -1)
        if self.n_rr:
            h = torch.cat([h, r[:, None, :].expand(B, N, -1)], -1)
        logit = self.head(h).squeeze(-1)
        mf = m.float()
        return (logit * mf).sum(1) / mf.sum(1).clamp_min(1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, s):
        super().__init__()
        self.c1 = conv_bn(cin, cout, 7, s)
        self.c2 = nn.Sequential(nn.Conv1d(cout, cout, 7, 1, 3, bias=False), nn.BatchNorm1d(cout))
        self.sc = nn.Sequential() if (cin == cout and s == 1) else nn.Sequential(
            nn.Conv1d(cin, cout, 1, s, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        return torch.relu(self.c2(self.c1(x)) + self.sc(x))


class ResNet1D(nn.Module):
    def __init__(self, n_rr=3, record=False):
        super().__init__()
        self.net = nn.Sequential(conv_bn(N_LEADS, 32, 7, 2 if record else 1), ResBlock(32, 32, 1),
                                 ResBlock(32, 48, 2), ResBlock(48, 64, 2), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Linear(64 + n_rr, 32), nn.ReLU(), nn.Linear(32, 1))
        self.n_rr = n_rr

    def forward(self, x, m, r=None):
        g = self.net(x * m[..., None].float()).squeeze(-1)
        if self.n_rr:
            g = torch.cat([g, r], -1)
        return self.head(g).squeeze(-1)


class CNNBiLSTM(nn.Module):
    """Simplified dilated-conv + BiLSTM model in the spirit of DConv-LSTM-Net (not faithful)."""

    def __init__(self, n_rr=3, record=False):
        super().__init__()
        s = 4 if record else 2
        self.conv = nn.Sequential(
            nn.Conv1d(N_LEADS, 32, 7, s, 3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, 5, 1, 4, dilation=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(32, 32, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(64 + n_rr, 32), nn.ReLU(), nn.Linear(32, 1))
        self.n_rr = n_rr

    def forward(self, x, m, r=None):
        h = self.conv(x * m[..., None].float()).transpose(1, 2)
        o, _ = self.lstm(h)
        g = o.mean(1)
        if self.n_rr:
            g = torch.cat([g, r], -1)
        return self.head(g).squeeze(-1)


class MultiBranch(nn.Module):
    """Lead-specific encoders whose features are concatenated (in the spirit of MLBF-Net)."""

    def __init__(self, n_rr=3, record=False, d=16):
        super().__init__()
        self.enc = nn.ModuleList([TemporalEncoder(1, d, record, width=(8, 16, 16)) for _ in range(N_LEADS)])
        self.head = nn.Sequential(nn.Linear(N_LEADS * d + n_rr, 32), nn.ReLU(), nn.Linear(32, 1))
        self.n_rr = n_rr

    def forward(self, x, m, r=None):
        x = x * m[..., None].float()
        hs = [e(x[:, i:i + 1]) * m[:, i:i + 1].float() for i, e in enumerate(self.enc)]
        g = torch.cat(hs, -1)
        if self.n_rr:
            g = torch.cat([g, r], -1)
        return self.head(g).squeeze(-1)


MODELS = {
    "leadweaver": lambda **k: LeadWeaver(**k),
    "gcn_phys": lambda **k: LeadWeaver(graph="gcn", adj="phys", **k),
    "identity": lambda **k: LeadWeaver(graph="cheb+gat", adj="identity", **k),
    "uniform": lambda **k: LeadWeaver(graph="cheb+gat", adj="uniform", **k),
    "cheb_learned": lambda **k: LeadWeaver(graph="cheb", adj="learned", **k),
    "cheb_only": lambda **k: LeadWeaver(graph="cheb", adj="hybrid", **k),
    "gat_only": lambda **k: LeadWeaver(graph="gat", adj="hybrid", **k),
    "early_cnn": lambda **k: EarlyFusionCNN(**k),
    "late_cnn": lambda **k: LateFusionCNN(**k),
    "resnet1d": lambda **k: ResNet1D(**k),
    "cnn_bilstm": lambda **k: CNNBiLSTM(**k),
    "multibranch": lambda **k: MultiBranch(**k),
}


def build_model(name, n_rr=3, record=False):
    return MODELS[name](n_rr=n_rr, record=record)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
