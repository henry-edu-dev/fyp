# data_provider/data_loader_custom.py

import os

import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from utils.timefeatures import time_features


class Dataset_Custom(Dataset):
    """
    Windowed dataset for electricity demand/generation forecasting.

    Reads two CSVs:
      - data_path:        the region/split this Dataset instance serves
      - source_data_path: the region the scaler is fit on (usually the
                           same region; differs only for zero-shot
                           experiments, where the scaler stays fixed to
                           the training region regardless of which
                           region's data is being windowed)

    Column layout after __read_data__: ['date'] + non_target_cols + target_cols
    """

    def __init__(self, configs, root_path, data_path, flag='train', size=None,
                 features='M', target=None, scale=True, timeenc=0, freq='h',
                 percent=100):
        assert flag in ['train', 'val', 'test']
        assert target is not None, "target column list must be provided"

        self.configs = configs
        self.num_train = configs.num_train
        self.num_test = configs.num_test
        self.task_name = configs.task_name  # always 'long_term_forecast' in this project

        self.source_data_path = configs.source_data_path
        # = number of non-target feature columns
        self.forecast_dim = configs.forecast_dim
        # full input column list (covariates + target)
        self.feature_cols = configs.feature_cols

        self.seq_len, self.label_len, self.pred_len = size

        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]
        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        # tot_len = number of valid (seq_len, label_len+pred_len) windows in this split
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

        if scale:
            # per-target std, useful for de-standardized error reporting
            self.std_ = self.target_scaler.scale_

    def __read_data__(self):
        self.scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        try:
            df_source = pd.read_csv(os.path.join(
                self.root_path, self.source_data_path))
            df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        except UnicodeDecodeError:
            df_source = pd.read_csv(os.path.join(
                self.root_path, self.source_data_path), encoding='SHIFT-JIS')
            df_raw = pd.read_csv(os.path.join(
                self.root_path, self.data_path), encoding='SHIFT-JIS')

        if self.feature_cols is None:
            self.feature_cols = df_raw.columns[1:]
        non_target_cols = [
            c for c in self.feature_cols if c not in ('date', *self.target)]

        df_raw = df_raw[['date'] + non_target_cols + self.target]
        df_source = df_source[['date'] + non_target_cols + self.target]

        num_vali = len(df_raw) - self.num_train - self.num_test
        # lookback window is needed before the val/test start, so val/test
        # borders start seq_len earlier than the raw split point
        border1s = [0, self.num_train - self.seq_len,
                    len(df_raw) - self.num_test - self.seq_len]
        border2s = [self.num_train, self.num_train + num_vali, len(df_raw)]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0 and self.percent != 100:
            # shrink the training window while keeping the seq_len lookback offset
            border2 = (border2 - self.seq_len) * \
                self.percent // 100 + self.seq_len

        df_data = df_raw[df_raw.columns[1:]]
        df_target = df_raw[self.target]
        df_data_source = df_source[df_source.columns[1:]]
        df_target_source = df_source[self.target]

        if self.scale:
            # scaler is ALWAYS fit on the source domain's train split, never
            # on the split being built here — this is what keeps zero-shot
            # evaluation (train on region A, test on region B) leak-free
            self.scaler.fit(df_data_source[border1s[0]:border2s[0]].values)
            self.target_scaler.fit(
                df_target_source[border1s[0]:border2s[0]].values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        self._build_windows(df_raw, data, border1, border2)

    def _build_windows(self, df_raw, data, border1, border2):
        df_stamp = df_raw[['date']][border1:border2].copy()
        df_stamp['date'] = pd.to_datetime(df_stamp['date'])

        if self.timeenc == 0:
            df_stamp['month'] = df_stamp['date'].dt.month
            df_stamp['day'] = df_stamp['date'].dt.day
            df_stamp['weekday'] = df_stamp['date'].dt.weekday
            df_stamp['hour'] = df_stamp['date'].dt.hour
            data_stamp = df_stamp.drop(columns=['date']).values
        else:  # timeenc == 1
            data_stamp = time_features(pd.DatetimeIndex(
                df_stamp['date']), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        if self.features == 'S':
            # single-target mode: assumes target is the single last column
            self.data_x = data[border1:border2, -1:]
            self.data_y = data[border1:border2, -1:]
        else:  # 'M': full multivariate window in, target subset out
            self.data_x = data[border1:border2, :len(self.feature_cols)]
            self.data_y = data[border1:border2, -len(self.target):]

        # non-target covariates only — this is the "known future" branch
        # (e.g. weather forecast) fed to the Feature Extractor
        self.data_forecast = data[border1:border2, :self.forecast_dim]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        # safety net; DataLoader shouldn't exceed tot_len anyway
        s_begin = index % self.tot_len
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end, :]
        seq_y = self.data_y[r_begin:r_end, :]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        x_forecast = self.data_forecast[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, x_forecast

    def __len__(self):
        return self.tot_len

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)
