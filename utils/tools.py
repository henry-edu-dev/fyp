# utils/tools.py

import os
import pickle
import random
import shutil

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

plt.switch_backend('agg')


def set_seed(seed: int = 2024):
    """
    Seed every source of randomness we know about, and force
    deterministic CUDA kernels. Call this ONCE, at the very top of
    main.py, before building the model or the dataloaders.

    Note: deterministic=True can make some CUDA ops slower or throw
    if an op has no deterministic implementation. If that happens,
    either set warn_only=True or accept nondeterminism for that op.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def seed_worker(worker_id):
    """
    Pass this as worker_init_fn to any DataLoader that uses
    num_workers > 0 and shuffle=True. Without it, each worker
    process spins up its own unseeded RNG for augmentation/shuffling,
    which is a common hidden source of run-to-run variance.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_config(config, filepath):
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
    with open(filepath, 'wb') as f:
        pickle.dump(config, f)
    print(f"Saved config to: {filepath}")


def load_config(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def adjust_learning_rate(optimizer, scheduler, epoch, args, printout=True, accelerator=None):
    """
    Note: the paper's reported setup (Section 2.4) uses initial LR
    0.001 with a x0.95 decay per epoch for 10 epochs — that's the
    'PEMS' schedule below, not 'type1'/'type2'/'type3'.
    """
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {2: 5e-5, 4: 1e-5, 6: 5e-6,
                     8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch <
                     3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'PEMS':
        lr_adjust = {epoch: args.learning_rate * (0.95 ** (epoch // 1))}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    else:
        raise ValueError(f"Unknown lradj type: {args.lradj}")

    if epoch in lr_adjust:
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout:
            msg = f'Updating learning rate to {lr}'
            accelerator.print(msg) if accelerator is not None else print(msg)


class EarlyStopping:
    def __init__(self, accelerator=None, patience=7, verbose=False, delta=0, save_mode=True):
        self.accelerator = accelerator
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.save_mode = save_mode

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(
                f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            msg = f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...'
            self.accelerator.print(
                msg) if self.accelerator is not None else print(msg)
        torch.save(model.state_dict(), os.path.join(path, 'checkpoint'))
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def del_files(dir_path):
    shutil.rmtree(dir_path)


def load_content(args):
    """
    Loads the text prompt for prompt-based LLM baselines (e.g. TimeLLM).
    MultiAttLLM itself doesn't use this — its whole point is skipping
    prompt design (Section 2.2) — but keep it if you're reproducing
    TimeLLM as a baseline (Table 6 / Section 4.2).
    """
    file = 'ETT' if 'ETT' in args.data else args.data
    with open(f'./dataset/prompt_bank/{file}.txt', 'r', encoding='utf-8') as f:
        return f.read()


def visual(true, preds=None, name='./pic/test.pdf'):
    """Plot ground truth vs. prediction for a single forecast window."""
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    plt.close()


def heatmap(data, output_file):
    """Correlation heatmap across dataset features (e.g. demand vs. weather vars)."""
    data_coor = data.corr()
    mask = np.zeros_like(data_coor, dtype=bool)
    mask[np.triu_indices_from(mask)] = False
    data_coor.to_csv(output_file + '.csv')

    plt.rcParams.update({'font.size': 8})
    plt.subplots(figsize=(18, 22), dpi=1080, facecolor='w')
    sns.heatmap(
        data_coor, annot=True, mask=mask, vmin=-1, vmax=1, square=True,
        cmap="viridis", fmt='.2f', annot_kws={"size": 8},
        cbar_kws={'shrink': 0.85, 'aspect': 13}
    )
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.savefig(f'{output_file}.png')
    plt.close()


def cal_accuracy(y_pred, y_true):
    """Classification accuracy — only relevant if you add anomaly detection later."""
    return np.mean(y_pred == y_true)
