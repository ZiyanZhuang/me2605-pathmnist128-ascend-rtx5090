#!/usr/bin/env python3
import argparse, json, os, platform, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from models import ResNet18

def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_split(path, split):
    z = np.load(path)
    x = z[f'{split}_images'].astype(np.float32) / 127.5 - 1.0
    y = z[f'{split}_labels'].reshape(-1).astype(np.int64)
    x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
    return x, torch.from_numpy(y)

def evaluate(model, x, y, device, batch_size, cache=False):
    model.eval(); total = 0.0; correct = 0; n = len(y)
    with torch.no_grad():
        if cache:
            gx, gy = x, y
            for i in range(0, n, batch_size):
                out = model(gx[i:i+batch_size]); loss = nn.functional.cross_entropy(out, gy[i:i+batch_size], reduction='sum')
                total += float(loss.item()); correct += int((out.argmax(1) == gy[i:i+batch_size]).sum().item())
        else:
            for i in range(0, n, batch_size):
                xb = x[i:i+batch_size].to(device, non_blocking=True); yb = y[i:i+batch_size].to(device, non_blocking=True)
                out = model(xb); loss = nn.functional.cross_entropy(out, yb, reduction='sum')
                total += float(loss.item()); correct += int((out.argmax(1) == yb).sum().item())
    return total / n, correct / n

def eval_test_metrics(model, x, y, device, batch_size, cache):
    model.eval(); preds=[]
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            xb = x[i:i+batch_size] if cache else x[i:i+batch_size].to(device, non_blocking=True)
            preds.append(model(xb).argmax(1).detach().cpu())
    p = torch.cat(preds).numpy(); t = y.detach().cpu().numpy()
    metrics = {}
    for c, name in [(8, 'TUM'), (6, 'NORM'), (7, 'STR')]:
        tp = int(((p == c) & (t == c)).sum()); fp = int(((p == c) & (t != c)).sum()); fn = int(((p != c) & (t == c)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        metrics[name] = {'precision': prec, 'recall': rec, 'f1': 2*prec*rec/max(prec+rec, 1e-12), 'support': int((t == c).sum())}
    metrics['macro_f1_3'] = sum(metrics[k]['f1'] for k in ['TUM','NORM','STR']) / 3
    metrics['accuracy'] = float((p == t).mean())
    return metrics

def main(args):
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    seed_all(args.seed)
    train_x, train_y = load_split(args.data, 'train')
    val_x, val_y = load_split(args.data, 'val')
    test_x, test_y = load_split(args.data, 'test')
    cache = args.mode == 'optimized'
    if cache:
        train_x, train_y = train_x.to(device), train_y.to(device)
        val_x, val_y = val_x.to(device), val_y.to(device)
    model = ResNet18(in_channels=3, num_classes=9).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)
    criterion = nn.CrossEntropyLoss()
    n = len(train_y); steps = (n + args.batch_size - 1) // args.batch_size
    history=[]; first_cross=None; best_val=float('inf'); best_state=None
    run_start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train(); g = torch.Generator().manual_seed(args.seed + epoch); order = torch.randperm(n, generator=g)
        loss_buf=[]; train_sum=0.0; train_count=0; epoch_start=time.perf_counter()
        for j in range(steps):
            idx = order[j*args.batch_size:min((j+1)*args.batch_size, n)]
            if cache:
                idxd = idx.to(device, non_blocking=True); xb = train_x.index_select(0, idxd); yb = train_y.index_select(0, idxd)
            else:
                xb = train_x[idx].to(device, non_blocking=True); yb = train_y[idx].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=False)
            outp = model(xb); loss = criterion(outp, yb); loss.backward(); optimizer.step()
            bs = len(yb); train_count += bs
            if cache:
                loss_buf.append(loss.detach() * bs)
            else:
                train_sum += float(loss.detach().item()) * bs
        if device.type == 'cuda': torch.cuda.synchronize()
        val_ce, val_acc = evaluate(model, val_x, val_y, device, args.batch_size, cache)
        if cache:
            train_sum = float(torch.stack(loss_buf).sum().item())
        train_ce = train_sum / train_count
        elapsed = time.perf_counter() - run_start
        row = {'epoch': epoch + 1, 'steps': steps, 'train_ce': train_ce, 'val_ce': val_ce, 'val_acc': val_acc, 'epoch_seconds': time.perf_counter()-epoch_start, 'elapsed_seconds': elapsed, 'lr': optimizer.param_groups[0]['lr']}
        history.append(row); print(json.dumps(row), flush=True)
        if val_ce < best_val: best_val=val_ce; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if args.target is not None and first_cross is None and val_ce <= args.target: first_cross = {'epoch': epoch+1, 'seconds': elapsed, 'val_ce': val_ce}
        scheduler.step()
    if device.type == 'cuda': torch.cuda.synchronize()
    final_seconds = time.perf_counter() - run_start
    torch.save({'model': best_state or model.state_dict(), 'history': history, 'mode': args.mode, 'seed': args.seed, 'best_val_ce': best_val}, out/'checkpoint.pt')
    if cache:
        test_x, test_y = test_x.to(device), test_y.to(device)
    model.load_state_dict(best_state or model.state_dict()); test_metrics = eval_test_metrics(model, test_x, test_y, device, args.batch_size, cache)
    env = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'device': str(device), 'mode': args.mode, 'seed': args.seed, 'batch_size': args.batch_size, 'epochs': args.epochs, 'cache': cache, 'deferred_scalar_read': cache}
    result = {'env': env, 'final_seconds': final_seconds, 'steps_total': args.epochs*steps, 'best_val_ce': best_val, 'first_crossing': first_cross, 'history': history, 'test_metrics': test_metrics}
    (out/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'summary': {'mode': args.mode, 'final_seconds': final_seconds, 'best_val_ce': best_val, 'first_crossing': first_cross, 'test_macro_f1_3': test_metrics['macro_f1_3']}}, indent=2), flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--output', required=True); p.add_argument('--mode', choices=['baseline','optimized'], required=True); p.add_argument('--epochs', type=int, default=100); p.add_argument('--batch-size', type=int, default=128); p.add_argument('--seed', type=int, default=20261116); p.add_argument('--target', type=float, default=None); p.add_argument('--cpu', action='store_true'); main(p.parse_args())
