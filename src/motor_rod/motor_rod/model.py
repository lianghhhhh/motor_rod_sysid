"""神經狀態空間模型 (NSSM)。

LinearNSSM (cfg.model_type = "linear")
    x[k+1] = A x[k] + B u[k]          f_net = nn.Linear(n + m, n, bias=False), 權重就是 [A | B]
    y[k]   = C x[k]                   g_net = nn.Linear(n, p, bias=False),     權重就是 C
    D 固定為 0 (力矩要經過積分才變成角度/角速度, 沒有直接穿透)

NonlinearNSSM (cfg.model_type = "nonlinear")
    x[k+1] = x[k] + f(x[k], u[k])     f: 兩層 tanh MLP (殘差形式, dt 很小時比直接學 x[k+1] 穩定)
    y[k]   = g(x[k])                  g: 一層 tanh MLP
    ABCD 是 f, g 在平衡點的 Jacobian: A = I + df/dx, B = df/du, C = dg/dx

兩個模型都在「縮放過」的單位上訓練: u_n = u / u_scale, y_n = y / y_scale (只除不減,
這樣線性模型縮放前後仍然是線性的, 換回物理單位只要 B / u_scale、diag(y_scale) C)。
"""

import json

import numpy as np
import torch
import torch.nn as nn


class _NSSM(nn.Module):
    """共用部分: x[k+1] = step(x[k], u[k]), y[k] = g_net(x[k])。"""

    def output(self, x):
        return self.g_net(x)

    def forward(self, u_seq, x0):
        """u_seq [batch, T, m], x0 [batch, n] -> y [batch, T, p] (開迴路模擬)。"""
        x, ys = x0, []
        for t in range(u_seq.shape[1]):
            ys.append(self.output(x))
            x = self.step(x, u_seq[:, t])
        return torch.stack(ys, dim=1)


class LinearNSSM(_NSSM):
    def __init__(self, state_dim: int, input_dim: int, output_dim: int):
        super().__init__()
        self.state_dim = state_dim
        self.f_net = nn.Linear(state_dim + input_dim, state_dim, bias=False)
        self.g_net = nn.Linear(state_dim, output_dim, bias=False)
        with torch.no_grad():
            # A 從 0.9 I 附近開始: 穩定, 長序列 rollout 時梯度不會爆掉
            self.f_net.weight[:, :state_dim] = 0.9 * torch.eye(state_dim) \
                + 0.01 * torch.randn(state_dim, state_dim)
            self.f_net.weight[:, state_dim:] = 0.1 * torch.randn(state_dim, input_dim)

    def step(self, x, u):
        return self.f_net(torch.cat([x, u], dim=-1))

    def abcd(self):
        """縮放單位下的 (A, B, C, D), numpy。"""
        W = self.f_net.weight.detach().cpu().numpy()
        n = self.state_dim
        C = self.g_net.weight.detach().cpu().numpy()
        return W[:, :n], W[:, n:], C, np.zeros((C.shape[0], W.shape[1] - n))


class NonlinearNSSM(_NSSM):
    def __init__(self, state_dim: int, input_dim: int, output_dim: int, hidden: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.f_net = nn.Sequential(
            nn.Linear(state_dim + input_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, state_dim),
        )
        self.g_net = nn.Sequential(
            nn.Linear(state_dim, 32), nn.Tanh(),
            nn.Linear(32, output_dim),
        )
        with torch.no_grad():   # 一開始 f 很小 -> x[k+1] ~ x[k], 長序列 rollout 穩定
            self.f_net[-1].weight.mul_(0.01)
            self.f_net[-1].bias.zero_()

    def step(self, x, u):
        return x + self.f_net(torch.cat([x, u], dim=-1))

    def equilibrium(self, u0, iterations: int = 5000, tol: float = 1e-9):
        """固定 u = u0, 從 x = 0 一直迭代 x <- step(x, u0) 到收斂 (同 Dynamics-model/test_nonlinear.py)。"""
        x = torch.zeros(1, self.state_dim)
        u = torch.as_tensor(u0, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            for i in range(iterations):
                x_next = self.step(x, u)
                if torch.norm(x_next - x) < tol:
                    return x_next, i + 1
                x = x_next
        return x, iterations

    def abcd(self, x_eq=None, u_eq=None):
        """在平衡點線性化 (縮放單位)。"""
        if u_eq is None:
            u_eq = torch.zeros(1, self.input_dim)
        if x_eq is None:
            x_eq, _ = self.equilibrium(u_eq)
        jac = torch.autograd.functional.jacobian
        A = jac(lambda x: self.step(x, u_eq), x_eq).reshape(self.state_dim, self.state_dim)
        B = jac(lambda u: self.step(x_eq, u), u_eq).reshape(self.state_dim, self.input_dim)
        C = jac(self.output, x_eq).reshape(-1, self.state_dim)
        D = np.zeros((C.shape[0], self.input_dim))
        return A.numpy(), B.numpy(), C.numpy(), D


def build_model(cfg):
    if cfg.model_type == "linear":
        return LinearNSSM(cfg.state_dim, cfg.input_dim, cfg.output_dim)
    if cfg.model_type == "nonlinear":
        return NonlinearNSSM(cfg.state_dim, cfg.input_dim, cfg.output_dim, cfg.nonlinear_hidden)
    raise ValueError(f"model_type 只能是 'linear' 或 'nonlinear', 收到 {cfg.model_type!r}")


def load_model(cfg):
    model = build_model(cfg)
    model.load_state_dict(torch.load(cfg.model_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


class Scaler:
    """只縮放不平移: u_n = u / u_scale, y_n = y / y_scale。"""

    def __init__(self, u_scale, y_scale):
        self.u_scale = torch.as_tensor(u_scale, dtype=torch.float32)
        self.y_scale = torch.as_tensor(y_scale, dtype=torch.float32)

    @classmethod
    def fit(cls, u, y):
        """u [N, T, m], y [N, T, p] -> 各通道的標準差 (太小就用 1)。"""
        u_s = u.reshape(-1, u.shape[-1]).std(dim=0)
        y_s = y.reshape(-1, y.shape[-1]).std(dim=0)
        u_s[u_s < 1e-8] = 1.0
        y_s[y_s < 1e-8] = 1.0
        return cls(u_s, y_s)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"u_scale": self.u_scale.tolist(), "y_scale": self.y_scale.tolist()}, f, indent=4)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["u_scale"], d["y_scale"])

    def to_physical(self, A, B, C, D):
        """縮放單位的 ABCD -> 物理單位 (V, rad, rad/s)。"""
        us = self.u_scale.numpy()
        ys = self.y_scale.numpy()
        return A, B / us[None, :], np.diag(ys) @ C, np.diag(ys) @ D / us[None, :]
