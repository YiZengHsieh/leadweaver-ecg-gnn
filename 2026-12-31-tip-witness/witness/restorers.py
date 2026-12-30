"""Restorers under audit. Classical ones are our own code; networks use released weights."""
import os, functools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
from skimage.restoration import denoise_tv_chambolle, denoise_nl_means
from .ops import prox_data, wiener, Down

WD = os.environ.get('WITNESS_WEIGHTS', 'data/weights')
T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()[None, None]


class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        for i in range(5): setattr(s, f'conv{i+1}', nn.Conv2d(nf + i * gc, gc if i < 4 else nf, 3, 1, 1))
    def forward(s, x):
        f = [x]
        for i in range(4): f.append(F.leaky_relu(getattr(s, f'conv{i+1}')(torch.cat(f, 1)), .2))
        return x + .2 * s.conv5(torch.cat(f, 1))


class RRDB(nn.Module):
    def __init__(s, names):
        super().__init__(); s.names = names
        for n in names: setattr(s, n, RDB())
    def forward(s, x):
        y = x
        for n in s.names: y = getattr(s, n)(y)
        return x + .2 * y


class RRDBNet(nn.Module):
    """x4 generator shared by ESRGAN, BSRGAN and Real-ESRGAN (two key-name conventions)."""
    def __init__(s, real):
        super().__init__(); s.real = real; C = lambda a, b: nn.Conv2d(a, b, 3, 1, 1)
        n = dict(body='body', up1='conv_up1', up2='conv_up2', hr='conv_hr', tr='conv_body') if real else \
            dict(body='RRDB_trunk', up1='upconv1', up2='upconv2', hr='HRconv', tr='trunk_conv')
        s.n = n; rn = ['rdb1', 'rdb2', 'rdb3'] if real else ['RDB1', 'RDB2', 'RDB3']
        s.conv_first = C(3, 64); setattr(s, n['body'], nn.Sequential(*[RRDB(rn) for _ in range(23)]))
        for k in ('tr', 'up1', 'up2', 'hr'): setattr(s, n[k], C(64, 64))
        s.conv_last = C(64, 3)
    def forward(s, x):
        g = lambda k: getattr(s, s.n[k]); a = lambda t: F.leaky_relu(t, .2)
        f = s.conv_first(x); f = f + g('tr')(g('body')(f))
        f = a(g('up1')(F.interpolate(f, scale_factor=2))); f = a(g('up2')(F.interpolate(f, scale_factor=2)))
        return s.conv_last(a(g('hr')(f)))


class Block(nn.Module):
    """Window self-attention block (window 8, shift 0 or 4)."""
    def __init__(s, d, h, shift):
        super().__init__(); s.h, s.shift = h, shift
        s.norm1, s.norm2 = nn.LayerNorm(d), nn.LayerNorm(d); s.attn = nn.Module(); s.mlp = nn.Module()
        s.attn.qkv, s.attn.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.attn.relative_position_bias_table = nn.Parameter(torch.zeros(225, h))
        s.mlp.fc1, s.mlp.fc2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        c = torch.stack(torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij')).flatten(1)
        r = c[:, :, None] - c[:, None] + 7; s.idx = (r[0] * 15 + r[1]).flatten()
    @staticmethod
    def win(x): B, H, W, C = x.shape; return x.view(B, H // 8, 8, W // 8, 8, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, 64, C)
    def forward(s, x):
        B, H, W, C = x.shape; z = s.norm1(x); k = s.shift
        if k: z = torch.roll(z, (-k, -k), (1, 2))
        z = s.win(z); n = z.shape[0]
        q, kk, v = s.attn.qkv(z).view(n, 64, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        A = (q * (C // s.h) ** -.5) @ kk.transpose(-1, -2)
        A = A + s.attn.relative_position_bias_table[s.idx].view(64, 64, -1).permute(2, 0, 1)
        if k:
            m = torch.zeros(1, H, W, 1); c = 0
            for a in (slice(0, -8), slice(-8, -k), slice(-k, None)):
                for b in (slice(0, -8), slice(-8, -k), slice(-k, None)): m[:, a, b] = c; c += 1
            m = s.win(m)[..., 0]; A = A + ((m[:, None] - m[:, :, None]) != 0)[:, None] * -100.
        z = s.attn.proj((A.softmax(-1) @ v).transpose(1, 2).reshape(n, 64, C))
        z = z.view(B, H // 8, W // 8, 8, 8, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)
        x = x + (torch.roll(z, (k, k), (1, 2)) if k else z)
        return x + s.mlp.fc2(F.gelu(s.mlp.fc1(s.norm2(x))))


class SwinIR(nn.Module):
    """SwinIR-M x4 (embedding 180, 6 x 6 blocks, 6 heads); input sides must be multiples of 8."""
    def __init__(s, d=180):
        super().__init__(); C = lambda a, b: nn.Conv2d(a, b, 3, 1, 1)
        s.conv_first = C(3, d); s.patch_embed = nn.Module(); s.patch_embed.norm = nn.LayerNorm(d); s.layers = nn.ModuleList()
        for _ in range(6):
            l = nn.Module(); l.residual_group = nn.Module(); l.conv = C(d, d)
            l.residual_group.blocks = nn.ModuleList([Block(d, 6, 4 * (i % 2)) for i in range(6)]); s.layers.append(l)
        s.norm = nn.LayerNorm(d); s.conv_after_body = C(d, d); s.conv_before_upsample = nn.Sequential(C(d, 64), nn.LeakyReLU())
        s.upsample = nn.Sequential(C(64, 256), nn.PixelShuffle(2), C(64, 256), nn.PixelShuffle(2)); s.conv_last = C(64, 3)
        s.mean = torch.tensor([.4488, .4371, .4040]).view(1, 3, 1, 1)
    def forward(s, x):
        f = s.conv_first(x - s.mean); z = s.patch_embed.norm(f.permute(0, 2, 3, 1))
        for l in s.layers:
            r = z
            for b in l.residual_group.blocks: z = b(z)
            z = r + l.conv(z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        f = f + s.conv_after_body(s.norm(z).permute(0, 3, 1, 2))
        return s.conv_last(s.upsample(s.conv_before_upsample(f))) + s.mean


class Res(nn.Module):
    def __init__(s, n):
        super().__init__(); s.res = nn.Sequential(nn.Conv2d(n, n, 3, 1, 1, bias=False), nn.ReLU(), nn.Conv2d(n, n, 3, 1, 1, bias=False))
    def forward(s, x): return x + s.res(x)


class DRUNet(nn.Module):
    def __init__(s, nc=(64, 128, 256, 512), nb=4):
        super().__init__(); c = lambda a, b: nn.Conv2d(a, b, 3, 1, 1, bias=False)
        s.m_head = c(2, nc[0])
        for i in range(3):
            setattr(s, f'm_down{i+1}', nn.Sequential(*[Res(nc[i]) for _ in range(nb)], nn.Conv2d(nc[i], nc[i+1], 2, 2, bias=False)))
            setattr(s, f'm_up{i+1}', nn.Sequential(nn.ConvTranspose2d(nc[i+1], nc[i], 2, 2, bias=False), *[Res(nc[i]) for _ in range(nb)]))
        s.m_body = nn.Sequential(*[Res(nc[3]) for _ in range(nb)]); s.m_tail = c(nc[0], 1)
    def forward(s, x):
        x1 = s.m_head(x); x2 = s.m_down1(x1); x3 = s.m_down2(x2); x4 = s.m_down3(x3)
        x = s.m_body(x4); x = s.m_up3(x + x4); x = s.m_up2(x + x3); x = s.m_up1(x + x2)
        return s.m_tail(x + x1)


def ircnn_net():
    L = []; d = [1, 2, 3, 4, 3, 2, 1]
    for i, k in enumerate(d):
        L += [nn.Conv2d(1 if i == 0 else 64, 64 if i < 6 else 1, 3, 1, k, k)] + ([nn.ReLU()] if i < 6 else [])
    m = nn.Module(); m.model = nn.Sequential(*L); m.forward = lambda x: x - m.model(x); return m


@functools.lru_cache(None)
def net(name):
    p = os.path.join(WD, name)
    sd = torch.load(p, map_location='cpu', weights_only=True); sd = sd.get('params_ema', sd.get('params', sd))
    m = DRUNet() if 'drunet' in name else SwinIR() if 'Swin' in name else RRDBNet('Real' in name)
    sd = {k: v for k, v in sd.items() if 'attn_mask' not in k and 'position_index' not in k}
    m.load_state_dict(sd, strict=True); return m.eval()


@functools.lru_cache(None)
def ircnn(idx):
    sd = torch.load(os.path.join(WD, 'ircnn_gray.pth'), map_location='cpu', weights_only=True)[str(idx)]
    m = ircnn_net(); m.load_state_dict(sd); return m.eval()


@torch.no_grad()
def drunet(x, s): return (net('drunet_gray.pth')(torch.cat([T(x), torch.full((1, 1) + x.shape, float(s))], 1)))[0, 0].numpy().astype(float)
@torch.no_grad()
def ircnn_dn(x, s):
    m = ircnn(int(np.clip(np.ceil(s * 255 / 2) - 1, 0, 24))); t = T(x); return (t - m.model(t))[0, 0].numpy().astype(float)
def bm3d_dn(x, s):
    import bm3d; return np.asarray(bm3d.bm3d(x, s, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING), float).reshape(x.shape)
def tv_dn(x, s, k=1.0): return denoise_tv_chambolle(x, weight=k * s, max_num_iter=60)
def nlm_dn(x, s): return denoise_nl_means(x, 5, 9, h=.8 * s, sigma=s, fast_mode=True)


def hqs(op, y, sigma, dn, S, n=8, s1=49 / 255, lam=.23):
    """Plug-and-play half-quadratic splitting with the DPIR noise schedule."""
    x = wiener(op, y, S, sigma ** 2)
    for sk in np.geomspace(s1, max(sigma, 2.55 / 255), n):
        x = prox_data(op, x, y, lam * sigma ** 2 / sk ** 2); x = np.clip(dn(x, sk), -.2, 1.2)
    return x


@torch.no_grad()
def gan(y, name): return net(name)(T(y).repeat(1, 3, 1, 1)).mean(1)[0].numpy().astype(float)
def bicubic(y, op): return cv2.resize(y, op.shape[::-1], interpolation=cv2.INTER_CUBIC)
def rl(op, y, sigma, n=20):
    x = np.maximum(y, 1e-3).copy()
    for _ in range(n): x = x * np.maximum(op.KT(np.maximum(y, 1e-3) / np.maximum(op.K(x), 1e-3)), 0)
    return np.clip(x, 0, 1.2)


def registry(task):
    H = lambda dn, **k: (lambda op, y, s, S: hqs(op, y, s, dn, S, **k))
    W = lambda op, y, s, S: wiener(op, y, S, s ** 2)
    D = lambda dn: (lambda op, y, s, S: dn(y, s))
    G = lambda n: (lambda op, y, s, S: gan(y, n))
    R = {'sr': {'Bicubic': lambda op, y, s, S: bicubic(y, op), 'Wiener': W, 'TV': H(lambda x, s: tv_dn(x, s, .5)),
                'SwinIR': G('SwinIR_x4.pth'),
                'PnP-DRUNet': H(drunet), 'ESRGAN': G('ESRGAN.pth'), 'BSRGAN': G('BSRGAN.pth'), 'Real-ESRGAN': G('RealESRGAN_x4plus.pth')},
         'deblur': {'Wiener': W, 'RL': lambda op, y, s, S: rl(op, y, s), 'TV': H(lambda x, s: tv_dn(x, s, .5)),
                    'PnP-BM3D': H(bm3d_dn), 'PnP-IRCNN': H(ircnn_dn), 'PnP-DRUNet': H(drunet)},
         'denoise': {'Wiener': W, 'TV': D(tv_dn), 'NLM': D(nlm_dn), 'BM3D': D(bm3d_dn), 'IRCNN': D(ircnn_dn), 'DRUNet': D(drunet)},
         'mri': {'Zero-filled': lambda op, y, s, S: op.KT(y), 'Wiener': W, 'TV': H(lambda x, s: tv_dn(x, s, .5), n=20), 'PnP-DRUNet': H(drunet, n=20)}}
    return R[task]
