from datetime import datetime

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


def normalize(df):
    load_min = df['load'].min()
    load_max = df['load'].max()
    df['nor_load'] = 0
    df['nor_load'] = (df['load'] - load_min) / (load_max - load_min)

    # temperature_min = df['temp'].min()
    # temperature_max = df['temp'].max()
    # df['nor_temp'] = 0
    # df['nor_temp'] = (df['temp'] - temperature_min) / (temperature_max - temperature_min)

    return df, load_min, load_max, # temperature_min, temperature_max


def build_original_table(df):
    begin_time = df.loc[0, 'time']
    end_time = df.loc[df.shape[0] - 1, 'time']
    should_total_hours = (datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S") -
                          datetime.strptime(begin_time, "%Y-%m-%d %H:%M:%S")).days * 24

    time_col = pd.date_range(begin_time, periods=should_total_hours, freq='1h')
    df2 = pd.DataFrame(columns=['time'])
    df2['time'] = time_col
    df['time'] = df['time'].astype('datetime64[ns]')
    df3 = pd.merge(df2, df, how='outer', on=['time'])

    df3.sort_values('time', inplace=True)
    df3.reset_index(drop=True, inplace=True)
    df3.fillna(0, inplace=True)
    return df3


def fill_value_into_null(df):
    for index in range(df.shape[0]):
        if df.loc[index, 'load'] == 0:
            try:
                df.loc[index, 'load'] = df.loc[index - 24, 'load']
            except:
                pass
    return df


def one_hot(data, feature):
    onehot = pd.get_dummies(data[feature], dtype=float)
    df = data.drop(feature, axis=1)
    data = df.join(onehot)
    return data


def get_train_xy(df, seq_length):
    X = []
    Y = []
    for i in range(df.shape[0] - 2 * seq_length):
        X.append(np.array(df.loc[i: i + seq_length - 1, 'nor_load']))
        Y.append(np.array(df.loc[i + seq_length: i + 2 * seq_length - 1, 'nor_load']))
    X = np.array(X)
    Y = np.array(Y)
    return X, Y


def get_val_xy(df, seq_length):
    X = []
    Y = []
    for i in range(df.shape[0] // seq_length - 1):
        X.append(np.array(df.loc[i * seq_length: (i + 1) * seq_length - 1, 'nor_load']))
        Y.append(np.array(df.loc[(i + 1) * seq_length: (i + 2) * seq_length - 1, 'nor_load']))
    X = np.array(X)
    Y = np.array(Y)
    return X, Y


def search_daily_separation_point(df):
    load_trace = df['load']
    sum_of_each_sep_point = [0] * 24
    for i in range(load_trace.shape[0]):
        sum_of_each_sep_point[i % 24] += load_trace[i]
    sep_point = np.argmin(sum_of_each_sep_point)
    return sep_point


class LoadDataset(Dataset):
    def __init__(self, x, y):
        self.data, self.label = x, y

    def __getitem__(self, index):
        return self.data[index], self.label[index]

    def __len__(self):
        return len(self.data)


def cal_cv_rmse(pred, y_true):
    """
    liao 2021 Applied Energy 里面的metrics：CV-RMSE（公式5）
    0.328，0.352 这个level
    :param pred: vector
    :param y_true:
    :return:
    """
    import numpy as np
    pred = np.array(pred)
    y_true = np.array(y_true)
    if pred.shape != y_true.shape:
        raise ValueError("pred.shape != y_true.shape")
    return np.power(np.square(pred - y_true).sum() / pred.shape[0], 0.5) \
        / (y_true.sum() / pred.shape[0])
