"""
pinn_tcc23.py
Thuc nghiem cho bai bao:
  "Ung dung giai tich mot bien va nhieu bien trong mang no-ron thong tin vat ly (PINN)
   giai cac bai toan vat ly"

Cac vi du (chay rieng tung cai bang --only):
  newton   Bai 1:  Lam nguoi Newton      dT/dt = -k (T - Ta),       so sanh RK4 (h = 0.1)
  osc      Bai 2a: Dao dong tat dan       m x'' + c x' + ks x = 0,   so sanh RK4 (300 buoc)
  inverse  Bai 2b: Bai toan nguoc - hoc he so can c tu 40 diem do co nhieu 1%
  heat     Bai 3:  Truyen nhiet 1D        u_t = D u_xx,              so sanh FTCS (21 x 101, r = 0.4)
  relu     Bai 2a voi ReLU thay tanh (Bang 5)
  report   Doc cac ket qua da luu -> in Bang 3, 4, 5 va ve Hinh 1-4

Chay tren Colab (dan code vao o, sua dong cuoi), vi du:
  main(["--only", "newton"])           # chi bai 1
  main(["--only", "heat"])             # chi bai 3
  main(["--only", "report"])           # in bang + ve hinh tu cac bai da chay xong
  main(["--only", "newton", "osc", "inverse", "heat", "relu"])   # chay het (mac dinh)
  main(["--quick", "--only", "newton"])                          # chay thu sieu nhanh
Dong lenh:  python pinn_tcc23.py --only heat

Moi vi du chay xong duoc luu ngay vao results/<ten>.pkl, nen bi ngat cung khong mat.
Mac dinh: 1 seed, so vong lap vua phai cho CPU. Muon nhieu hon: --seeds 3 --adam2 20000 ...
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

torch.set_default_dtype(torch.float64)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES_DIR, FIG_DIR = "results", "figures"


# ----------------------------------------------------------------------------- tien ich
def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def grad(y, x):
    """Dao ham cua y theo x bang vi phan tu dong (quy tac dao ham ham hop).
    allow_unused: voi ReLU, dao ham cap 2 khong phu thuoc x -> tra ve 0."""
    g = torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(x) if g is None else g


def rel_l2(pred, exact):
    return float(np.linalg.norm(pred - exact) / np.linalg.norm(exact))


class MLP(nn.Module):
    """u_theta = f_L o ... o f_1 (ham hop), f_l(z) = sigma(W z + b)."""

    def __init__(self, n_in, width, depth, act="tanh"):
        super().__init__()
        Act = nn.Tanh if act == "tanh" else nn.ReLU
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), Act()]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)   # Xavier [12]
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def train(params, loss_fn, n_adam, n_lbfgs, lr=1e-3, track=None, log_every=10, print_every=1000):
    """Adam (ha gradient) roi L-BFGS (tua Newton).
    Tra ve: lich su loss [(vong, loss)], lich su dai luong theo doi, thoi gian (s)."""
    hist, thist = [], []
    sync()
    t_start = time.perf_counter()

    opt = torch.optim.Adam(params, lr=lr)
    for it in range(n_adam):
        opt.zero_grad()
        L = loss_fn()
        L.backward()
        opt.step()
        if it % log_every == 0 or it == n_adam - 1:
            hist.append((it, L.item()))
            if track is not None:
                thist.append((it, track()))
        if (it + 1) % print_every == 0:
            print(f"      Adam {it + 1}/{n_adam}  loss = {L.item():.3e}  "
                  f"({time.perf_counter() - t_start:.0f} s)", flush=True)

    if n_lbfgs > 0:
        counter = {"k": n_adam}
        lb = torch.optim.LBFGS(params, lr=1.0, max_iter=n_lbfgs, max_eval=int(1.25 * n_lbfgs),
                               history_size=50, tolerance_grad=1e-11, tolerance_change=1e-14,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            L = loss_fn()
            L.backward()
            if counter["k"] % log_every == 0:
                hist.append((counter["k"], L.item()))
                if track is not None:
                    thist.append((counter["k"], track()))
            counter["k"] += 1
            return L

        lb.step(closure)
        print(f"      L-BFGS xong  loss = {hist[-1][1]:.3e}  "
              f"({time.perf_counter() - t_start:.0f} s)", flush=True)

    sync()
    return hist, thist, time.perf_counter() - t_start


def rk4(f, y0, t_end, n):
    """Runge-Kutta bac 4, n buoc deu tren [0, t_end]."""
    h = t_end / n
    t = np.linspace(0.0, t_end, n + 1)
    Y = np.zeros((n + 1, len(y0)))
    Y[0] = y0
    for i in range(n):
        ti, yi = t[i], Y[i]
        k1 = f(ti, yi)
        k2 = f(ti + h / 2, yi + h / 2 * k1)
        k3 = f(ti + h / 2, yi + h / 2 * k2)
        k4 = f(ti + h, yi + h * k3)
        Y[i + 1] = yi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Y


# ----------------------------------------------------------------------------- Bai toan 1
NEWTON = dict(Ta=25.0, T0=90.0, k=0.3, tmax=10.0)


def newton_exact(t):
    p = NEWTON
    return p["Ta"] + (p["T0"] - p["Ta"]) * np.exp(-p["k"] * t)


def run_newton(seed, cfg):
    """Chuan hoa: t~ = t/tmax, y = (T - Ta)/(T0 - Ta)  =>  dy/dt~ = -k*tmax*y, y(0) = 1
    (quy tac ham hop: dT/dt = (T0 - Ta)/tmax * dy/dt~)."""
    set_seed(seed)
    p = NEWTON
    model = MLP(1, 20, 3).to(DEV)
    tr = torch.rand(cfg.nr1, 1, device=DEV, requires_grad=True)   # diem collocation
    t0 = torch.zeros(1, 1, device=DEV)

    def loss():
        y = model(tr)
        R = grad(y, tr) + p["k"] * p["tmax"] * y                    # phan du
        return (R ** 2).mean() + ((model(t0) - 1.0) ** 2).mean()

    hist, _, tt = train(list(model.parameters()), loss, cfg.adam1, cfg.lbfgs)

    t_test = np.linspace(0, p["tmax"], 1000)
    with torch.no_grad():
        y = model(torch.tensor(t_test / p["tmax"], device=DEV).view(-1, 1)).cpu().numpy().ravel()
    T_pinn = p["Ta"] + (p["T0"] - p["Ta"]) * y
    T_ex = newton_exact(t_test)

    # RK4, rk1 buoc (mac dinh 100, h = 0.1), noi suy tuyen tinh len luoi kiem tra
    s = time.perf_counter()
    tg, Y = rk4(lambda t, T: -p["k"] * (T - p["Ta"]), np.array([p["T0"]]), p["tmax"], cfg.rk1)
    T_rk = np.interp(t_test, tg, Y[:, 0])
    t_rk = time.perf_counter() - s

    return dict(eps=rel_l2(T_pinn, T_ex), time=tt, eps_ref=rel_l2(T_rk, T_ex), time_ref=t_rk,
                final_loss=hist[-1][1], hist=hist, t=t_test, pinn=T_pinn, exact=T_ex)


# ----------------------------------------------------------------------------- Bai toan 2
OSC = dict(m=1.0, c=0.4, ks=4.0, tmax=10.0)


def osc_exact(t):
    p = OSC
    d = p["c"] / (2 * p["m"])
    w = np.sqrt(p["ks"] / p["m"] - d ** 2)
    return np.exp(-d * t) * (np.cos(w * t) + d / w * np.sin(w * t))


def run_osc(seed, cfg, act="tanh", inverse=False):
    """Bien chuan hoa t~ = t/tmax: x_t = x_t~/tmax, x_tt = x_t~t~/tmax^2.
    inverse=True: c la tham so hoc duoc (khoi tao 1.0), them so hang khop du lieu."""
    set_seed(seed)
    p = OSC
    model = MLP(1, 32, 4, act).to(DEV)
    params = list(model.parameters())
    if inverse:
        c_par = nn.Parameter(torch.tensor(1.0, device=DEV))
        params.append(c_par)
    tr = torch.rand(cfg.nr2, 1, device=DEV, requires_grad=True)
    t0 = torch.zeros(1, 1, device=DEV, requires_grad=True)

    if inverse:
        t_obs = np.linspace(0, p["tmax"], cfg.nd)
        x_obs = osc_exact(t_obs) + 0.01 * np.random.randn(cfg.nd)      # nhieu 1% bien do
        td = torch.tensor(t_obs / p["tmax"], device=DEV).view(-1, 1)
        xd = torch.tensor(x_obs, device=DEV).view(-1, 1)

    def loss():
        c = c_par if inverse else p["c"]
        x = model(tr)
        xt = grad(x, tr)
        xtt = grad(xt, tr)
        R = p["m"] * xtt / p["tmax"] ** 2 + c * xt / p["tmax"] + p["ks"] * x
        x0 = model(t0)
        v0 = grad(x0, t0) / p["tmax"]
        L = (R ** 2).mean() + 10.0 * (((x0 - 1.0) ** 2).mean() + (v0 ** 2).mean())
        if inverse:
            L = L + ((model(td) - xd) ** 2).mean()
        return L

    track = (lambda: c_par.item()) if inverse else None
    hist, thist, tt = train(params, loss, cfg.adam2, cfg.lbfgs, track=track)

    t_test = np.linspace(0, p["tmax"], 1000)
    with torch.no_grad():
        x_pinn = model(torch.tensor(t_test / p["tmax"], device=DEV).view(-1, 1)).cpu().numpy().ravel()
    x_ex = osc_exact(t_test)
    out = dict(eps=rel_l2(x_pinn, x_ex), time=tt, hist=hist, t=t_test, pinn=x_pinn, exact=x_ex,
               final_loss=hist[-1][1])

    if inverse:
        out.update(c=c_par.item(), c_hist=thist, t_obs=t_obs, x_obs=x_obs,
                   dc=abs(c_par.item() - p["c"]) / p["c"] * 100)
    elif act == "tanh":
        # RK4 cho he y = (x, v)
        s = time.perf_counter()
        f = lambda t, y: np.array([y[1], -(p["c"] * y[1] + p["ks"] * y[0]) / p["m"]])
        tg, Y = rk4(f, np.array([1.0, 0.0]), p["tmax"], cfg.rk2)
        x_rk = np.interp(t_test, tg, Y[:, 0])
        out.update(eps_ref=rel_l2(x_rk, x_ex), time_ref=time.perf_counter() - s)
    return out


# ----------------------------------------------------------------------------- Bai toan 3
D_HEAT = 0.1


def heat_exact(x, t):
    return np.exp(-D_HEAT * np.pi ** 2 * t) * np.sin(np.pi * x)


def ftcs(nx=21, r=0.4, T=1.0):
    """Sai phan hien: u_i^{n+1} = u_i^n + r (u_{i+1}^n - 2u_i^n + u_{i-1}^n), r = D dt/dx^2."""
    dx = 1.0 / (nx - 1)
    dt = r * dx * dx / D_HEAT
    nt = int(round(T / dt))
    x = np.linspace(0, 1, nx)
    u = np.sin(np.pi * x)
    U = [u.copy()]
    for _ in range(nt):
        un = u.copy()
        u[1:-1] = un[1:-1] + r * (un[2:] - 2 * un[1:-1] + un[:-2])
        u[0] = u[-1] = 0.0
        U.append(u.copy())
    return x, np.linspace(0, nt * dt, nt + 1), np.array(U)      # U[n, i] = u(x_i, t_n)


def run_heat(seed, cfg):
    set_seed(seed)
    model = MLP(2, 50, 4).to(DEV)
    xr = torch.rand(cfg.nr3, 2, device=DEV, requires_grad=True)   # cot 0: x, cot 1: t
    x0 = torch.rand(cfg.n0, 1, device=DEV)
    X0 = torch.cat([x0, torch.zeros_like(x0)], 1)
    U0 = torch.sin(np.pi * x0)
    tb = torch.rand(cfg.nb, 1, device=DEV)
    h = cfg.nb // 2
    XB = torch.cat([torch.cat([torch.zeros(h, 1, device=DEV), tb[:h]], 1),
                    torch.cat([torch.ones(cfg.nb - h, 1, device=DEV), tb[h:]], 1)], 0)

    def loss():
        u = model(xr)
        g = grad(u, xr)                       # (u_x, u_t): dao ham rieng
        ux, ut = g[:, 0:1], g[:, 1:2]
        uxx = grad(ux, xr)[:, 0:1]
        R = ut - D_HEAT * uxx
        return (R ** 2).mean() + ((model(X0) - U0) ** 2).mean() + (model(XB) ** 2).mean()

    hist, _, tt = train(list(model.parameters()), loss, cfg.adam3, cfg.lbfgs)

    xs = np.linspace(0, 1, 201)
    ts = np.linspace(0, 1, 201)
    XX, TT = np.meshgrid(xs, ts)               # TT[j, i] = t_j, XX[j, i] = x_i
    with torch.no_grad():
        inp = torch.tensor(np.stack([XX.ravel(), TT.ravel()], 1), device=DEV)
        u_pinn = model(inp).cpu().numpy().reshape(XX.shape)
    u_ex = heat_exact(XX, TT)

    s = time.perf_counter()
    xg, tg, U = ftcs()
    interp = RegularGridInterpolator((tg, xg), U, bounds_error=False, fill_value=None)
    u_fd = interp(np.stack([TT.ravel(), XX.ravel()], 1)).reshape(XX.shape)
    t_fd = time.perf_counter() - s

    return dict(eps=rel_l2(u_pinn, u_ex), time=tt, eps_ref=rel_l2(u_fd, u_ex), time_ref=t_fd,
                final_loss=hist[-1][1], hist=hist, X=XX, T=TT, pinn=u_pinn, exact=u_ex)


# ----------------------------------------------------------------------------- danh sach vi du
EXPS = {
    "newton":  (lambda s, cfg: run_newton(s, cfg),                "Bai 1  - lam nguoi Newton"),
    "osc":     (lambda s, cfg: run_osc(s, cfg),                   "Bai 2a - dao dong tat dan"),
    "inverse": (lambda s, cfg: run_osc(s, cfg, inverse=True),     "Bai 2b - bai toan nguoc"),
    "heat":    (lambda s, cfg: run_heat(s, cfg),                  "Bai 3  - truyen nhiet 1D"),
    "relu":    (lambda s, cfg: run_osc(s, cfg, act="relu"),       "Bai 2a voi ReLU"),
}
ADAM_OF = {"newton": "adam1", "osc": "adam2", "inverse": "adam2", "heat": "adam3", "relu": "adam2"}


def load_results():
    D = {}
    for name in EXPS:
        path = os.path.join(RES_DIR, f"{name}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as fh:
                D[name] = pickle.load(fh)
    return D


# ----------------------------------------------------------------------------- bang + hinh
def ms(vals, fmt="{:.2e}"):
    v = np.array(vals, dtype=float)
    if len(v) == 1:
        return fmt.format(v[0])
    return (fmt + " ± " + fmt).format(v.mean(), v.std())


def report():
    D = load_results()
    if not D:
        print("Chua co ket qua nao trong thu muc results/. Hay chay mot vi du truoc.")
        return
    g = lambda name, f: [r[f] for r in D[name]["runs"]]

    rows = [("newton", "1. Lam nguoi Newton", lambda c: f"RK4, {c['rk1']} buoc"),
            ("osc", "2a. Dao dong tat dan", lambda c: f"RK4, {c['rk2']} buoc"),
            ("heat", "3. Truyen nhiet 1D", lambda c: "FTCS, 21 x 101")]
    if any(k in D for k, _, _ in rows):
        print("\n**Bang 3.** Sai so L2 tuong doi va thoi gian tinh\n")
        print("| Bai toan | PINN: eps | PINN: thoi gian (s) | So sanh | So sanh: eps | So sanh: thoi gian (s) |")
        print("| --- | --- | --- | --- | --- | --- |")
        for key, name, ref in rows:
            if key in D:
                print(f"| {name} | {ms(g(key, 'eps'))} | {ms(g(key, 'time'), '{:.1f}')} | "
                      f"{ref(D[key]['cfg'])} | {ms(g(key, 'eps_ref'))} | {ms(g(key, 'time_ref'), '{:.2e}')} |")

    if "inverse" in D:
        print("\n**Bang 4.** Bai toan nguoc (c dung = 0.4, khoi tao 1.0)\n")
        print("| Dai luong | Gia tri |\n| --- | --- |")
        print(f"| c hoc duoc | {ms(g('inverse', 'c'), '{:.4f}')} |")
        print(f"| Sai so tuong doi cua c (%) | {ms(g('inverse', 'dc'), '{:.2f}')} |")
        print(f"| Sai so L2 tuong doi cua x(t) | {ms(g('inverse', 'eps'))} |")

    if "osc" in D or "relu" in D:
        print("\n**Bang 5.** Bai toan 2a theo ham kich hoat\n")
        print("| Ham kich hoat | eps | Ham mat mat cuoi |\n| --- | --- | --- |")
        for key, lab in [("osc", "tanh"), ("relu", "ReLU")]:
            if key in D:
                print(f"| {lab} | {ms(g(key, 'eps'))} | {ms(g(key, 'final_loss'))} |")

    print("\nCau hinh da chay:")
    for name, d in D.items():
        c = d["cfg"]
        print(f"  {name:8s}: seeds={c['seeds']}, Adam={c[ADAM_OF[name]]}, L-BFGS={c['lbfgs']}, "
              f"N_r={c['nr1'] if name == 'newton' else c['nr3'] if name == 'heat' else c['nr2']}")

    summary = {k: {f: [float(r[f]) for r in d["runs"]] for f in d["runs"][0]
                   if isinstance(d["runs"][0][f], (int, float))} for k, d in D.items()}
    summary["config"] = {k: d["cfg"] for k, d in D.items()}
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    make_figures(D)


def make_figures(D):
    os.makedirs(FIG_DIR, exist_ok=True)
    first = {k: d["runs"][0] for k, d in D.items()}
    made = []

    # Hinh 1: bai toan 1 va 2a (ve phan nao co)
    ode = [(k, ttl, xl, yl) for k, ttl, xl, yl in
           [("newton", "Bài toán 1: làm nguội Newton", "t (phút)", "T (°C)"),
            ("osc", "Bài toán 2a: dao động tắt dần", "t (s)", "x(t)")] if k in first]
    if ode:
        fig, ax = plt.subplots(2, len(ode), figsize=(5 * len(ode), 7), squeeze=False)
        for j, (k, ttl, xl, yl) in enumerate(ode):
            r = first[k]
            ax[0, j].plot(r["t"], r["exact"], "k-", lw=2, label="Nghiệm chính xác")
            ax[0, j].plot(r["t"], r["pinn"], "r--", lw=1.5, label="PINN")
            ax[0, j].set(xlabel=xl, ylabel=yl, title=ttl)
            ax[0, j].legend()
            ax[1, j].semilogy(r["t"], np.abs(r["pinn"] - r["exact"]) + 1e-16)
            ax[1, j].set(xlabel=xl, ylabel="Sai số tuyệt đối", title="Sai số tuyệt đối")
        fig.tight_layout()
        fig.savefig(f"{FIG_DIR}/fig1_ode.png", dpi=300)
        plt.close(fig)
        made.append("fig1_ode.png")

    # Hinh 2: bai toan 3
    if "heat" in first:
        r = first["heat"]
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        for a, Z, ttl in zip(ax, [r["pinn"], r["exact"], np.abs(r["pinn"] - r["exact"])],
                             ["PINN u_θ(x, t)", "Nghiệm chính xác u(x, t)", "Sai số |u_θ − u|"]):
            im = a.pcolormesh(r["X"], r["T"], Z, shading="auto", cmap="viridis")
            a.set(xlabel="x", ylabel="t", title=ttl)
            fig.colorbar(im, ax=a)
        fig.tight_layout()
        fig.savefig(f"{FIG_DIR}/fig2_heat.png", dpi=300)
        plt.close(fig)
        made.append("fig2_heat.png")

    # Hinh 3: duong cong ham mat mat
    curves = [(k, lab) for k, lab in [("newton", "Bài toán 1"), ("osc", "Bài toán 2a"),
                                      ("heat", "Bài toán 3")] if k in first]
    if curves:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for k, lab in curves:
            it, L = zip(*first[k]["hist"])
            line, = ax.semilogy(it, L, label=lab)
            ax.axvline(D[k]["cfg"][ADAM_OF[k]], color=line.get_color(), ls=":", lw=1)
        ax.set(xlabel="Vòng lặp", ylabel="J(θ)", title="Hàm mất mát (đường chấm: chuyển Adam → L-BFGS)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{FIG_DIR}/fig3_loss.png", dpi=300)
        plt.close(fig)
        made.append("fig3_loss.png")

    # Hinh 4: bai toan nguoc
    if "inverse" in first:
        r = first["inverse"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        it, cs = zip(*r["c_hist"])
        ax[0].plot(it, cs, "b-", label="c học được")
        ax[0].axhline(OSC["c"], color="k", ls="--", label="c đúng = 0,4")
        ax[0].axvline(D["inverse"]["cfg"]["adam2"], color="gray", ls=":", lw=1)
        ax[0].set(xlabel="Vòng lặp", ylabel="c", title="Hội tụ của hệ số cản")
        ax[0].legend()
        ax[1].plot(r["t"], r["exact"], "k-", lw=2, label="Nghiệm chính xác")
        ax[1].plot(r["t"], r["pinn"], "r--", lw=1.5, label="PINN (bài toán ngược)")
        ax[1].plot(r["t_obs"], r["x_obs"], "o", ms=4, mfc="none", label="Dữ liệu đo (nhiễu 1%)")
        ax[1].set(xlabel="t (s)", ylabel="x(t)", title="Nghiệm khôi phục")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(f"{FIG_DIR}/fig4_inverse.png", dpi=300)
        plt.close(fig)
        made.append("fig4_inverse.png")

    print("\nDa luu results.json va hinh trong figures/: " + ", ".join(made))


# ----------------------------------------------------------------------------- main
def main(argv=None):
    """argv: danh sach tham so khi goi tu notebook, vd main(["--only", "heat"]).
    parse_known_args bo qua tham so '-f ...' ma Jupyter/Colab tu them vao."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list(EXPS), choices=list(EXPS) + ["report"],
                    help="cac vi du can chay")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="chay thu sieu nhanh")
    # So vong lap mac dinh vua phai cho CPU
    ap.add_argument("--adam1", type=int, default=2000)
    ap.add_argument("--adam2", type=int, default=5000)
    ap.add_argument("--adam3", type=int, default=3000)
    ap.add_argument("--lbfgs", type=int, default=300, help="so vong L-BFGS toi da")
    ap.add_argument("--nr1", type=int, default=100)
    ap.add_argument("--nr2", type=int, default=300)
    ap.add_argument("--nr3", type=int, default=1000)
    ap.add_argument("--n0", type=int, default=100)
    ap.add_argument("--nb", type=int, default=100)
    ap.add_argument("--nd", type=int, default=40)
    ap.add_argument("--rk1", type=int, default=100)
    ap.add_argument("--rk2", type=int, default=300)
    cfg, _ = ap.parse_known_args(argv)
    if cfg.quick:
        cfg.seeds, cfg.adam1, cfg.adam2, cfg.adam3, cfg.lbfgs = 1, 300, 300, 300, 50

    print(f"Thiet bi: {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else ""),
          flush=True)
    os.makedirs(RES_DIR, exist_ok=True)

    for name in cfg.only:
        if name == "report":
            continue
        fn, label = EXPS[name]
        print(f"\n=== {label}  (Adam {getattr(cfg, ADAM_OF[name])} vong + L-BFGS {cfg.lbfgs}) ===",
              flush=True)
        runs = []
        for s in range(cfg.seeds):
            t = time.perf_counter()
            r = fn(s, cfg)
            runs.append(r)
            msg = f"c = {r['c']:.5f} (sai so {r['dc']:.2f}%)" if name == "inverse" else f"eps = {r['eps']:.3e}"
            print(f"  seed {s}: {msg}   [{time.perf_counter() - t:.0f} s]", flush=True)
            with open(os.path.join(RES_DIR, f"{name}.pkl"), "wb") as fh:   # luu ngay
                pickle.dump({"runs": runs, "cfg": vars(cfg)}, fh)

    report()


if __name__ == "__main__":
    # Dan vao o Colab: sua dong duoi, vi du main(["--only", "newton"]) hoac main(["--only", "report"])
    main()
