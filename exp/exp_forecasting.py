# exp/exp_forecasting.py

import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import ExpBasic
from utils.metrics import results_evaluation
from utils.tools import EarlyStopping, adjust_learning_rate, save_config, visual

warnings.filterwarnings('ignore')


class ExpForecast(ExpBasic):
    def __init__(self, args):
        super().__init__(args)

    # ---------------------------------------------------------------- setup

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()  # paper eq. 12

    def _forward(self, batch_x, batch_x_mark, batch_y_mark):
        """
        MultiAttLLM only consumes (x_enc, x_mark_enc, x_mark_dec) — x_dec is
        accepted by the model's signature but never read internally, so we
        pass None rather than build a decoder-priming tensor nobody uses.
        """
        with torch.autocast(device_type=self.device.type, enabled=self.args.use_amp):
            return self.model(batch_x, batch_x_mark, None, batch_y_mark)

    # ---------------------------------------------------------------- vali

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark, _ in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self._forward(batch_x, batch_x_mark, batch_y_mark)
                outputs = outputs[:, -self.args.pred_len:, -self.f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, -self.f_dim:]

                loss = criterion(outputs.detach().cpu(),
                                 batch_y.detach().cpu())
                total_loss.append(loss.item())

        self.model.train()
        return float(np.mean(total_loss))

    # ---------------------------------------------------------------- train

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        checkpoint_dir = os.path.join(
            self.args.checkpoints, setting, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        save_config(self.args, os.path.join(checkpoint_dir, 'configs.pkl'))

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(
            patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        scaler = torch.amp.GradScaler(
            device=self.device.type, enabled=self.args.use_amp)

        loss_records = {"epoch": [], "time_min": [],
                        "train_loss": [], "vali_loss": []}
        run_start = time.time()

        for epoch in range(self.args.train_epochs):
            self.model.train()
            epoch_start = time.time()
            train_loss = []

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, _) in enumerate(train_loader):
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self._forward(batch_x, batch_x_mark, batch_y_mark)
                outputs = outputs[:, -self.args.pred_len:, -self.f_dim:]
                target = batch_y[:, -self.args.pred_len:, -self.f_dim:]
                loss = criterion(outputs, target)
                train_loss.append(loss.item())

                scaler.scale(loss).backward()
                scaler.step(model_optim)
                scaler.update()

                verbose_every = max(1, train_steps // 5)
                if (i + 1) % verbose_every == 0:
                    print(
                        f"\titer {i + 1}/{train_steps} | epoch {epoch + 1} | loss {loss.item():.7f}")

            train_loss = float(np.mean(train_loss))
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            epoch_minutes = (time.time() - epoch_start) / 60

            loss_records["epoch"].append(epoch + 1)
            loss_records["time_min"].append(
                round((time.time() - run_start) / 60, 4))
            loss_records["train_loss"].append(train_loss)
            loss_records["vali_loss"].append(vali_loss)

            print(f" Epoch {epoch + 1} | {epoch_minutes:.2f} min | "
                  f"train_loss {train_loss:.7f} | vali_loss {vali_loss:.7f}")

            early_stopping(vali_loss, self.model, checkpoint_dir)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, scheduler=None,
                                 epoch=epoch + 1, args=self.args)

        # restore best checkpoint (lowest vali_loss), per Section 3.3's protocol
        self.model.load_state_dict(torch.load(
            os.path.join(checkpoint_dir, 'checkpoint')))

        run_dir = os.path.join(self.args.checkpoints, setting)
        pd.DataFrame(loss_records).to_csv(os.path.join(
            run_dir, "loss_records.csv"), index=False)
        print("Loss records saved to:", os.path.join(
            run_dir, "loss_records.csv"))

        if torch.cuda.is_available() and self.device.type == 'cuda':
            # Paper Fig. 10-11 compare memory footprint across LLM backbones —
            # this is the raw data for reproducing that comparison.
            peak_gb = torch.cuda.max_memory_allocated(
                self.device) / (1024 ** 3)
            with open(os.path.join(run_dir, f"memory_peak_{peak_gb:.2f}GB.txt"), "w") as f:
                f.write(torch.cuda.memory_summary(
                    device=self.device, abbreviated=False))
            print(f"Peak CUDA memory: {peak_gb:.2f} GB")

        return self.model

    # ---------------------------------------------------------------- test

    def test(self, setting, load_checkpoint=False, path=None):
        test_data, test_loader = self._get_data(flag='test')

        run_dir = path or os.path.join(self.args.checkpoints, setting)
        os.makedirs(run_dir, exist_ok=True)

        if load_checkpoint:
            print('loading model')
            checkpoint_dir = os.path.join(run_dir, 'checkpoints')
            self.model.load_state_dict(torch.load(
                os.path.join(checkpoint_dir, 'checkpoint')))

        preds, trues = [], []
        self.model.eval()

        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark, _ in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self._forward(batch_x, batch_x_mark, batch_y_mark)
                outputs = outputs[:, -self.args.pred_len:, -
                                  self.f_dim:].cpu().numpy()
                batch_y = batch_y[:, -self.args.pred_len:, -
                                  self.f_dim:].cpu().numpy()

                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(
                        outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(
                        batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                preds.append(outputs)
                trues.append(batch_y)

        preds = np.concatenate(preds, axis=0).reshape(-1,
                                                      self.args.pred_len, self.args.c_out)
        trues = np.concatenate(trues, axis=0).reshape(-1,
                                                      self.args.pred_len, self.args.c_out)
        print('test shape:', preds.shape, trues.shape)

        trainable_params = sum(p.numel()
                               for p in self.model.parameters() if p.requires_grad)

        mse, rmse, nrmse, mae, mape, rae, r2, corr = results_evaluation(
            trues.flatten(), preds.flatten())
        print(f'mae:{mae:.4f}, r2:{r2:.4f}')

        os.makedirs('./results', exist_ok=True)
        with open('./results/result_long_term_forecast.txt', 'a') as f:
            f.write(f"{setting}\nmae:{mae:.4f}, rmse:{rmse:.4f}, r2:{r2:.4f}\n\n")

        stem = os.path.splitext(self.args.data_path)[0]
        np.save(os.path.join(run_dir, f'pred_{stem}.npy'), preds)
        np.save(os.path.join(run_dir, f'true_{stem}.npy'), trues)

        return self._per_target_evaluation(trues, preds, trainable_params, run_dir)

    # ---------------------------------------------------------------- per-target breakdown

    def _per_target_evaluation(self, trues, preds, trainable_params, path):
        """
        Every 'pred_len'-th row is one full non-overlapping forecast window
        (this project always runs features='M' — demand/fossil/renewable
        forecast together, per Fig. 9 — so this is the only path used).
        """
        stride = self.args.pred_len
        trues = trues[::stride].reshape(-1, self.args.c_out)
        preds = preds[::stride].reshape(-1, self.args.c_out)

        rows = []
        for idx, name in enumerate(self.args.target):
            t, p = trues[:, idx], preds[:, idx]
            self._plot_target(name, y_true=t, y_pred=p, path=path)

            mse, rmse, nrmse, mae, mape, rae, r2, corr = results_evaluation(
                t, p)
            print(f'{name}: mae={mae:.4f} rmse={rmse:.4f} r2={r2:.4f}')
            rows.append(dict(target=name, trainable_params=trainable_params,
                             mse=mse, rmse=rmse, nrmse=nrmse, mae=mae,
                             mape=mape, rae=rae, r2=r2, corr=corr))

        metrics_df = pd.DataFrame(rows).set_index('target')
        metrics_df.loc['mean'] = metrics_df.mean(numeric_only=True)
        print(metrics_df.loc['mean'])

        stem = os.path.splitext(self.args.data_path)[0]
        metrics_df.to_csv(os.path.join(path, f'metrics_{stem}.csv'))

        pred_df = pd.DataFrame({
            f'{name}_true': trues[:, idx] for idx, name in enumerate(self.args.target)
        } | {
            f'{name}_pred': preds[:, idx] for idx, name in enumerate(self.args.target)
        })
        pred_df.to_csv(os.path.join(path, f'predictions_{stem}.csv'))

        return pred_df, metrics_df

    def _plot_target(self, name, y_true, y_pred, path, weeks=7):
        window = self.args.pred_len * weeks
        x = np.arange(len(y_true) - window, len(y_true))

        plt.figure(figsize=(20, 5))
        plt.plot(x, y_true[-window:], "k-", label="True")
        plt.plot(x, y_pred[-window:], "r-", label="Forecast")
        plt.title(f'{name} — last {weeks} forecast windows')
        plt.xlabel("Hour index")
        plt.ylabel(name)
        plt.legend(loc="upper left")
        plt.savefig(os.path.join(path, f'{name}.png'))
        plt.close()
