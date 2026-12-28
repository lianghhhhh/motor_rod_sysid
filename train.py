"""訓練神經狀態空間模型: 用這個實驗資料夾底下「所有馬達」的訓練集訓練一個模型。

    python3 train.py

讀 results/<experiment>/motor*/train.csv (全部接起來; 包括 experiment.py 現在沒寫、但資料夾裡有的馬達),
依 config.model_type 訓練線性或非線性 NSSM。

損失函數是「整個回合的開迴路模擬誤差」: 從 x0 = 0 開始只餵電壓, 一路預測 900 步,
跟量到的 theta, omega 比 MSE。這種 output-error 的訓練方式, 學到的是能長時間預測的模型,
而不只是一步預測。

輸出 (results/<experiment>/models/):
  nssm_<type>_dim<n>.pth      驗證誤差最低的權重
  scaler_<type>_dim<n>.json   輸入/輸出的縮放係數 (取 ABCD 時要用)
  loss_<type>_dim<n>.png      訓練曲線
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

import torch  # noqa: E402

from motor_rod.config import DEFAULT_CONFIG  # noqa: E402
from motor_rod.dataset import load_episodes, stratified_split  # noqa: E402
from motor_rod.model import Scaler, build_model  # noqa: E402
from motor_rod.motors import read_all  # noqa: E402
from motor_rod.plots import plt, save  # noqa: E402


def r2(y, pred):
    """各通道 R^2 的平均。"""
    y = y.reshape(-1, y.shape[-1])
    pred = pred.reshape(-1, pred.shape[-1])
    ss_res = ((y - pred) ** 2).sum(dim=0)
    ss_tot = ((y - y.mean(dim=0)) ** 2).sum(dim=0).clamp_min(1e-12)
    return float((1 - ss_res / ss_tot).mean())


def fit(cfg, df) -> None:
    """用 df (所有馬達的訓練集) 訓練一個模型。"""
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    u, y, kinds, _ = load_episodes(df, cfg)
    scaler = Scaler.fit(u, y)
    un, yn = u / scaler.u_scale, y / scaler.y_scale
    train_idx, val_idx = stratified_split(kinds, cfg.val_ratio)
    print(f"{len(kinds)} 回合 x {cfg.seq_len} 步, 訓練 {len(train_idx)} / 驗證 {len(val_idx)} (每種訊號都抽一些當驗證)")
    print(f"  輸入 {cfg.input_cols} 縮放 {scaler.u_scale.numpy().round(4)}, "
          f"輸出 {cfg.target_cols} 縮放 {scaler.y_scale.numpy().round(4)}")
    print(f"模型: {cfg.model_type}, state_dim = {cfg.state_dim}, epochs = {cfg.epochs}, 學習率 = {cfg.learning_rate:g}")

    os.makedirs(cfg.model_dir, exist_ok=True)
    scaler.save(cfg.scaler_path)

    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=cfg.lr_decay_gamma)

    def run(indices, train):
        model.train(train)
        total, n = 0.0, 0
        order = torch.randperm(len(indices)).tolist() if train else range(len(indices))
        idx = [indices[i] for i in order]
        for s in range(0, len(idx), cfg.batch_size):
            b = idx[s:s + cfg.batch_size]
            with torch.set_grad_enabled(train):
                x0 = torch.zeros(len(b), cfg.state_dim)
                pred = model(un[b], x0)
                loss = torch.mean((pred - yn[b]) ** 2)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            total += loss.item() * len(b)
            n += len(b)
        return total / n

    best = float("inf")
    hist = {"train": [], "val": []}
    t0 = time.time()
    for epoch in range(cfg.epochs):
        tr = run(train_idx, True)
        va = run(val_idx, False) if val_idx else tr
        sched.step()
        hist["train"].append(tr)
        hist["val"].append(va)
        if va < best:
            best = va
            torch.save(model.state_dict(), cfg.model_path)
        if (epoch + 1) % cfg.log_every == 0 or epoch == 0:
            eta = (time.time() - t0) / (epoch + 1) * (cfg.epochs - epoch - 1)
            print(f"Epoch {epoch + 1:4d}/{cfg.epochs}  loss {tr:.3e} / val {va:.3e}  "
                  f"lr {opt.param_groups[0]['lr']:.1e}  ETA {eta:.0f}s", flush=True)

    model.load_state_dict(torch.load(cfg.model_path, weights_only=True))
    model.eval()
    held = val_idx or train_idx
    with torch.no_grad():
        pred = model(un[held], torch.zeros(len(held), cfg.state_dim))
    val_r2 = r2(yn[held], pred) * 100
    print(f"\n最佳驗證 loss {best:.3e}, 驗證集 R^2 = {val_r2:.3f}%")
    print(f"模型: {os.path.abspath(cfg.model_path)}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(hist["train"], label="train")
    ax.semilogy(hist["val"], label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("rollout MSE (scaled)")
    ax.grid(True)
    ax.legend()
    ax.set_title(f"{cfg.experiment}: {cfg.model_type} NSSM, state_dim={cfg.state_dim}")
    save(fig, os.path.join(cfg.model_dir, f"loss_{cfg.model_type}_dim{cfg.state_dim}.png"))


def main():
    cfg = DEFAULT_CONFIG
    print(f"實驗 {cfg.experiment}: 訓練資料 ({os.path.abspath(cfg.experiment_dir)})")
    df = read_all("train", cfg)
    if df is None:
        sys.exit(f"{os.path.abspath(cfg.experiment_dir)} 底下沒有任何 motor*/train.csv, "
                 f"先收資料: python3 collect.py train")
    fit(cfg, df)
    plt.close("all")
    print("下一步: python3 extract_abcd.py")


if __name__ == "__main__":
    main()
