
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


class KANLinear(nn.Module):
    def __init__(
        self,
        in_f,
        out_f,
        grid_size=5,
        spline_order=3,
        grid_range=(-2.0, 2.0)
    ):
        super().__init__()

        self.in_f = in_f
        self.out_f = out_f
        self.G = grid_size
        self.k = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size

        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1)
            * h + grid_range[0]
        )

        self.register_buffer(
            "grid",
            grid.expand(in_f, -1).contiguous()
        )

        self.base_weight = nn.Parameter(torch.empty(out_f, in_f))

        self.spline_weight = nn.Parameter(
            torch.empty(out_f, in_f, grid_size + spline_order)
        )

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(
            self.spline_weight,
            std=0.3 / math.sqrt(in_f)
        )

    def b_splines(self, x):

        g = self.grid
        x = x.unsqueeze(-1)

        b = (
            (x >= g[:, :-1]) &
            (x < g[:, 1:])
        ).to(x.dtype)

        for k in range(1, self.k + 1):

            b = (
                (x - g[:, :-(k + 1)]) /
                (g[:, k:-1] - g[:, :-(k + 1)]) *
                b[:, :, :-1]

                +

                (g[:, k + 1:] - x) /
                (g[:, k + 1:] - g[:, 1:-k]) *
                b[:, :, 1:]
            )

        return b

    def forward(self, x):

        with torch.autocast(
            device_type=x.device.type,
            enabled=False
        ):

            x = x.float()

            shape = x.shape[:-1]

            x = x.reshape(-1, self.in_f)

            y = F.linear(
                F.silu(x),
                self.base_weight
            )

            spline = self.b_splines(x).reshape(
                x.size(0), -1
            )

            y = y + F.linear(
                spline,
                self.spline_weight.reshape(
                    self.out_f, -1
                )
            )

            return y.reshape(*shape, self.out_f)


def make_net(dims, use_kan, drop=0.0):

    layers = []

    for i in range(len(dims) - 1):

        layers.append(nn.LayerNorm(dims[i]))

        if use_kan:
            layers.append(
                KANLinear(dims[i], dims[i + 1])
            )
        else:
            layers.append(
                nn.Linear(dims[i], dims[i + 1])
            )

        if i < len(dims) - 2:

            if not use_kan:
                layers.append(nn.GELU())

            if drop > 0:
                layers.append(nn.Dropout(drop))

    return nn.Sequential(*layers)


class DGSR(nn.Module):

    def __init__(self, d, use_kan=True):
        super().__init__()

        self.val = nn.Linear(d, d)

        self.init_asp = nn.Linear(d, d)
        self.init_ctx = nn.Linear(d, d)

        self.gate1 = make_net(
            [3 * d, 16, 1],
            use_kan
        )

        self.gate2 = make_net(
            [3 * d, 32, d],
            use_kan
        )

    def forward(self, h, a, c, mask):

        B, L, d = h.shape

        mask = mask.float()

        V = torch.tanh(self.val(h)).float()

        S_a = torch.tanh(self.init_asp(a)).float()
        S_c = torch.tanh(self.init_ctx(c)).float()

        Z_a = torch.ones(B, 1, device=h.device)
        Z_c = torch.ones(B, 1, device=h.device)

        alphas = []

        for t in range(L):

            m_t = mask[:, t:t + 1]

            alpha = torch.sigmoid(
                self.gate1(
                    torch.cat(
                        [h[:, t], a, S_a.to(h.dtype)],
                        -1
                    )
                )
            ).float() * m_t

            w_a = alpha
            w_c = (1 - alpha) * m_t

            Z_a2 = Z_a + w_a
            Z_c2 = Z_c + w_c

            S_a = (
                Z_a * S_a + w_a * V[:, t]
            ) / Z_a2

            S_c = (
                Z_c * S_c + w_c * V[:, t]
            ) / Z_c2

            Z_a, Z_c = Z_a2, Z_c2

            alphas.append(alpha)

        g = torch.sigmoid(
            self.gate2(
                torch.cat([S_a, S_c, a.float()], -1)
            )
        ).float()

        fused = g * S_a + (1 - g) * S_c

        return fused, {
            "alpha": torch.cat(alphas, 1),
            "g": g
        }


class ATKAN_DGSR(nn.Module):

    def __init__(
        self,
        enc_name="ProsusAI/finbert",
        variant="full",
        d=128,
        n_cls=3,
        drop=0.2
    ):
        super().__init__()

        self.variant = variant

        self.enc = AutoModel.from_pretrained(enc_name)

        D = self.enc.config.hidden_size

        self.use_dgsr = variant in ("dgsr_mlp", "full")

        use_kan = variant in ("kan_head", "full")

        if variant == "base":

            self.cls = nn.Sequential(
                nn.Dropout(drop),
                nn.Linear(D, n_cls)
            )

        else:

            self.proj = nn.Sequential(
                nn.Dropout(drop),
                nn.Linear(D, d),
                nn.LayerNorm(d)
            )

            if self.use_dgsr:
                self.dgsr = DGSR(d, use_kan)

            self.head = make_net(
                [2 * d, 64, n_cls],
                use_kan,
                drop
            )

    def forward(
        self,
        input_ids,
        attention_mask,
        aspect_mask,
        token_type_ids=None
    ):

        kw = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids

        H = self.enc(**kw).last_hidden_state

        if self.variant == "base":
            return self.cls(H[:, 0])

        h = self.proj(H)

        am = aspect_mask.unsqueeze(-1).to(h.dtype)

        a = (h * am).sum(1) / am.sum(1).clamp(min=1)

        c = h[:, 0]

        if self.use_dgsr:
            z, aux = self.dgsr(
                h, a, c, attention_mask
            )
        else:
            z = c

        logits = self.head(
            torch.cat([z.to(a.dtype), a], -1)
        )

        return logits
