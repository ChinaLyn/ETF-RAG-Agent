"""机器学习与深度学习：5 日收益预测、市场状态划分、样本外评估。

纪律：
- 只用截面当期及之前的信息构造特征，目标为未来 5 个交易日收益；
- 时间序列切分 train(≤2023) / val(2024) / test(≥2025)，不做随机打乱；
- 标准化、聚类、早停都只在训练/验证集上拟合；
- 报告样本外 IC、RankIC、方向准确率与含成本的策略净值，不美化结果。
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

SEQ_LEN = 30
HORIZON = 5
TRAIN_END = "2023-12-31"
VAL_END = "2024-12-31"
COST = 0.0005  # 单边 5bp，按仓位变化计

FEATURES = [
    "ret_1", "ret_5", "ret_20", "ret_60",
    "vol_20", "vol_60", "ma20_dev", "ma60_dev", "dd60", "rsi14",
    "amount_ratio", "bench_ret_20", "bench_vol_20", "corr_60",
]


# ---------------------------------------------------------------- 特征

def build_frame(daily: list[dict], bench: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(daily).set_index("day").sort_index()
    df.index = pd.to_datetime(df.index)
    b = pd.DataFrame(bench).set_index("day").sort_index()["tr"]
    b.index = pd.to_datetime(b.index)
    df["ret_1"] = df["tr"].pct_change()
    for n in (5, 20, 60):
        df[f"ret_{n}"] = df["tr"] / df["tr"].shift(n) - 1
    for n in (20, 60):
        df[f"vol_{n}"] = df["ret_1"].rolling(n).std() * math.sqrt(252)
    for n in (20, 60):
        df[f"ma{n}_dev"] = df["tr"] / df["tr"].rolling(n).mean() - 1
    df["dd60"] = df["tr"] / df["tr"].rolling(60).max() - 1

    delta = df["tr"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    df["amount_ratio"] = df["amount"].rolling(5).mean() / df["amount"].rolling(20).mean()

    bret = b.pct_change().rename("bret")
    df = df.join(bret, how="left")
    df["bret"] = df["bret"].fillna(0.0)
    df["bench_ret_20"] = b / b.shift(20) - 1
    df["bench_vol_20"] = df["bret"].rolling(20).std() * math.sqrt(252)
    df["corr_60"] = df["ret_1"].rolling(60).corr(df["bret"])

    df["target"] = df["tr"].shift(-HORIZON) / df["tr"] - 1
    df["fwd_20"] = df["tr"].shift(-20) / df["tr"] - 1
    return df


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df.index <= TRAIN_END]
    val = df[(df.index > TRAIN_END) & (df.index <= VAL_END)]
    test = df[df.index > VAL_END]
    return train, val, test


# ---------------------------------------------------------------- 评估

def _maxdd(nav: np.ndarray) -> float:
    peak = np.maximum.accumulate(nav)
    return float((nav / peak - 1).min()) if len(nav) else 0.0


def _nav_metrics(nav: np.ndarray, rets: np.ndarray) -> dict:
    if len(nav) < 3:
        return {}
    years = len(rets) / 252.0
    ann = float(nav[-1] ** (1 / years) - 1) if years > 0 else None
    vol = float(np.std(rets, ddof=1) * math.sqrt(252))
    mean = float(np.mean(rets))
    return {
        "total": round(float(nav[-1] - 1), 4), "ann": round(ann, 4) if ann else None,
        "vol": round(vol, 4), "sharpe": round(mean / vol * math.sqrt(252), 3) if vol else None,
        "mdd": round(_maxdd(nav), 4), "win_rate": round(float(np.mean(rets > 0)), 4),
    }


def _eval(pred: np.ndarray, actual: np.ndarray) -> dict:
    if len(pred) < 10:
        return {"n": len(pred)}
    ic = float(pd.Series(pred).corr(pd.Series(actual)))
    rank_ic = float(pd.Series(pred).corr(pd.Series(actual), method="spearman"))
    rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
    direction = float(np.mean(np.sign(pred) == np.sign(actual)))
    q = max(1, len(pred) // 5)
    order = np.argsort(pred)
    top = float(np.mean(actual[order[-q:]]))
    bottom = float(np.mean(actual[order[:q]]))
    return {
        "n": int(len(pred)), "ic": round(ic, 4), "rank_ic": round(rank_ic, 4),
        "direction": round(direction, 4), "rmse": round(rmse, 4),
        "top_quintile": round(top, 4), "bottom_quintile": round(bottom, 4),
        "spread": round(top - bottom, 4),
    }


def _strategy(dates: pd.DatetimeIndex, pred: np.ndarray, rets: np.ndarray,
              threshold: float = 0.0) -> dict:
    """预测为正则持有，否则空仓；按 T+1 生效并扣单边成本。"""
    pos = (pred > threshold).astype(float)
    pos = np.concatenate([[0.0], pos[:-1]])  # 前一日收盘的决策影响今日收益
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    strat = pos * rets - turn * COST
    nav = np.cumprod(1 + strat)
    hold = np.cumprod(1 + rets)
    return {
        "metrics": _nav_metrics(nav, strat),
        "hold_metrics": _nav_metrics(hold, rets),
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "nav": [round(float(x), 4) for x in nav],
        "hold_nav": [round(float(x), 4) for x in hold],
        "position": [round(float(x), 2) for x in pos],
        "exposure": round(float(np.mean(pos)), 4),
        "turnover": round(float(np.sum(turn) / max(1, len(turn))), 4),
    }


# ---------------------------------------------------------------- 机器学习

def run_ml(train, val, test, features: list[str]) -> dict:
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.04, max_depth=3, min_samples_leaf=30,
        l2_regularization=1.0, early_stopping=True, n_iter_no_change=30,
        validation_fraction=0.15, random_state=42,
    )
    model.fit(train[features], train["target"])
    pred = model.predict(test[features])
    val_pred = model.predict(val[features])

    imp = permutation_importance(
        model, val[features], val["target"], n_repeats=3,
        scoring="neg_mean_squared_error", random_state=42,
    )
    importance = sorted(
        [{"feature": f, "value": round(float(v), 6)} for f, v in zip(features, imp.importances_mean)],
        key=lambda x: -x["value"],
    )[:10]

    rets = test["ret_1"].fillna(0).to_numpy()
    strategy = _strategy(test.index, pred, rets)
    return {
        "backend": "HistGradientBoostingRegressor",
        "n_iter": int(model.n_iter_),
        "eval": _eval(pred, test["target"].to_numpy()),
        "val_eval": _eval(val_pred, val["target"].to_numpy()),
        "importance": importance,
        "strategy": strategy,
        "pred": [round(float(x), 5) for x in pred],
        "actual": [round(float(x), 5) for x in test["target"].to_numpy()],
        "dates": [d.strftime("%Y-%m-%d") for d in test.index],
    }


# ---------------------------------------------------------------- 深度学习

def _make_sequences(x: np.ndarray, y: np.ndarray, idx: np.ndarray, seq: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in idx:
        if i < seq - 1:
            continue
        xs.append(x[i - seq + 1:i + 1])
        ys.append(y[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def run_dl(train, val, test, features: list[str], seq: int = SEQ_LEN) -> dict:
    try:
        import torch
        from torch import nn
    except Exception as e:  # 无 torch 时退化为 sklearn MLP，并在报告里注明
        return _run_mlp_fallback(train, val, test, features, str(e))

    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))
    torch.manual_seed(42)

    scaler = StandardScaler().fit(train[features])
    x_all = scaler.transform(pd.concat([train, val, test])[features]).astype(np.float32)
    y_all = pd.concat([train, val, test])["target"].to_numpy(dtype=np.float32)
    all_index = train.index.append(val.index).append(test.index)
    pos = {d: i for i, d in enumerate(all_index)}

    def idx_of(part: pd.DataFrame) -> np.ndarray:
        return np.array([pos[d] for d in part.index], dtype=int)

    x_tr, y_tr = _make_sequences(x_all, y_all, idx_of(train), seq)
    x_va, y_va = _make_sequences(x_all, y_all, idx_of(val), seq)
    x_te, y_te = _make_sequences(x_all, y_all, idx_of(test), seq)

    class Net(nn.Module):
        def __init__(self, n_feat: int):
            super().__init__()
            self.lstm = nn.LSTM(n_feat, 32, batch_first=True)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(32, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1])).squeeze(-1)

    net = Net(len(features))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best, best_state, bad, epochs = 1e9, None, 0, 0

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(x_va)
    yv = torch.from_numpy(y_va)

    for epoch in range(40):
        net.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vloss = float(loss_fn(net(xv), yv))
        epochs = epoch + 1
        if vloss < best - 1e-6:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break

    if best_state:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(x_te)).numpy()
        val_pred = net(xv).numpy()
    actual = y_te

    rets = test["ret_1"].fillna(0).to_numpy()
    strategy = _strategy(test.index[-len(pred):], pred, rets[-len(pred):])
    return {
        "backend": f"PyTorch LSTM(hidden=32, seq={seq})",
        "epochs": epochs, "best_val_loss": round(best, 6),
        "n_train": int(len(x_tr)), "n_val": int(len(x_va)),
        "eval": _eval(pred, actual),
        "val_eval": _eval(val_pred, y_va),
        "strategy": strategy,
        "pred": [round(float(x), 5) for x in pred],
        "actual": [round(float(x), 5) for x in actual],
    }


def _run_mlp_fallback(train, val, test, features, reason: str) -> dict:
    from sklearn.neural_network import MLPRegressor

    scaler = StandardScaler().fit(train[features])
    model = MLPRegressor(hidden_layer_sizes=(32,), max_iter=400, random_state=42,
                         early_stopping=True, n_iter_no_change=20)
    model.fit(scaler.transform(train[features]), train["target"])
    pred = model.predict(scaler.transform(test[features]))
    rets = test["ret_1"].fillna(0).to_numpy()
    strategy = _strategy(test.index, pred, rets)
    return {
        "backend": "sklearn MLPRegressor（torch 不可用，已降级）",
        "fallback_reason": reason[:300],
        "eval": _eval(pred, test["target"].to_numpy()),
        "strategy": strategy,
        "pred": [round(float(x), 5) for x in pred],
        "actual": [round(float(x), 5) for x in test["target"].to_numpy()],
        "dates": [d.strftime("%Y-%m-%d") for d in test.index],
    }


# ---------------------------------------------------------------- 市场状态

STATE_NAMES = ["上行趋势", "震荡盘整", "下行回撤"]


def run_regime(df: pd.DataFrame) -> dict:
    cols = ["vol_20", "ret_20", "dd60"]
    train = df[df.index <= TRAIN_END].dropna(subset=cols)
    # 三列量纲差异大（波动 0.5 vs 收益 0.1），不标准化会让波动主导聚类
    scaler = StandardScaler().fit(train[cols])
    km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(scaler.transform(train[cols]))

    feat = df.dropna(subset=cols).copy()
    feat["state"] = km.predict(scaler.transform(feat[cols]))
    center = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=cols)
    order = center["ret_20"].sort_values(ascending=False).index.tolist()
    mapping = {old: STATE_NAMES[i] for i, old in enumerate(order)}
    feat["state_name"] = feat["state"].map(mapping)

    full = feat.dropna(subset=["fwd_20"])
    stats = []
    for name in STATE_NAMES:
        seg = full[full["state_name"] == name]
        if len(seg) == 0:
            continue
        stats.append({
            "state": name, "days": int(len(seg)),
            "share": round(len(seg) / len(full), 4),
            "mean_fwd20": round(float(seg["fwd_20"].mean()), 4),
            "positive": round(float((seg["fwd_20"] > 0).mean()), 4),
            "mean_vol20": round(float(seg["vol_20"].mean()), 4),
            "mean_ret20": round(float(seg["ret_20"].mean()), 4),
        })

    last = feat.iloc[-1]
    return {
        "stats": stats,
        "current": {"day": last.name.strftime("%Y-%m-%d"), "state": last["state_name"],
                    "vol_20": round(float(last["vol_20"]), 4),
                    "ret_20": round(float(last["ret_20"]), 4),
                    "dd60": round(float(last["dd60"]), 4)},
        "coverage": {"start": feat.index[0].strftime("%Y-%m-%d"),
                     "end": feat.index[-1].strftime("%Y-%m-%d")},
    }


# ---------------------------------------------------------------- 汇总

def run(facts: dict) -> dict:
    df = build_frame(facts["daily"], facts["bench_daily"])
    usable = df.dropna(subset=FEATURES + ["target"])
    train, val, test = _split(usable)
    if len(train) < 300 or len(test) < 60:
        raise SystemExit(f"样本不足：train={len(train)} test={len(test)}")

    ml = run_ml(train, val, test, FEATURES)
    dl = run_dl(train, val, test, FEATURES)
    regime = run_regime(df)
    return {
        "split": {"train": [train.index[0].strftime("%Y-%m-%d"), train.index[-1].strftime("%Y-%m-%d"), len(train)],
                  "val": [val.index[0].strftime("%Y-%m-%d"), val.index[-1].strftime("%Y-%m-%d"), len(val)],
                  "test": [test.index[0].strftime("%Y-%m-%d"), test.index[-1].strftime("%Y-%m-%d"), len(test)]},
        "features": FEATURES, "horizon": HORIZON, "cost": COST,
        "ml": ml, "dl": dl, "regime": regime,
    }
