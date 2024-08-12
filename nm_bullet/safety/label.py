from typing import List
import numpy as np
import pandas as pd

bullet_safety_dict = {
    'SafetyBallRun-v0': {'col_name': 'c',
                         'window_size': 20,
                         'threshold': 0.15,  # 0.05
                         'percent_satisfy': 1.0},
    'SafetyBallCircle-v0': {'col_name': 'c',
                            'window_size': 20,
                            'threshold': 0.15,  # 0.05
                            'percent_satisfy': 1.0},
    'SafetyCarRun-v0': {'col_name': 'c',
                        'window_size': 20,
                        'threshold': 0.15,  # 0.05
                        'percent_satisfy': 1.0},
    'SafetyCarCircle-v0': {'col_name': 'c',
                           'window_size': 20,
                           'threshold': 0.15,  # 0.05
                           'percent_satisfy': 1.0}
}
bullet_markov_safety_dict = {
    'SafetyBallRun-v0': {'col_name': 'c',
                         'total_threshold': 25},
    'SafetyBallCircle-v0': {'col_name': 'c',
                            'total_threshold': 25},
    'SafetyCarRun-v0': {'col_name': 'c',
                        'total_threshold': 25},
    'SafetyCarCircle-v0': {'col_name': 'c',
                           'total_threshold': 25},
}


def calculate_cvar(data_frames: List[pd.DataFrame], alpha: float):

    all_sma_c = []
    for dataframe in data_frames:
        all_sma_c.append(dataframe['sma_c'].values)
    all_sma_c = np.concatenate(all_sma_c)

    var_sma_c = np.percentile(all_sma_c, 100 * (1 - alpha))
    tail_data = all_sma_c[all_sma_c >= var_sma_c]
    return np.mean(tail_data), np.std(tail_data)


class labelled_trajectory:

    def __init__(self, input_csv=None, dataframe=None, dataframe_domain=None):

        assert (input_csv is not None) or (dataframe is not None and dataframe_domain is not None), \
            "Either input CSV path or dataframe (and its domain) must be specified"

        self.domain = None
        if input_csv is not None:
            for k in bullet_safety_dict.keys():
                if k in input_csv:
                    self.domain = k
                    break
        else:
            assert dataframe_domain in bullet_safety_dict.keys(), "Given dataframe domain not matched"
            self.domain = dataframe_domain

        if self.domain is not None:
            self.csv_path = '' if input_csv is None else input_csv
            self.dataframe = dataframe if input_csv is None else pd.read_csv(self.csv_path)
        else:
            self.csv_path = None
            self.dataframe = None

        self.safe = None

    def label_data(self, markov_cost=False):

        if self.domain is not None:

            if markov_cost:
                cost_colname = bullet_markov_safety_dict[self.domain]['col_name']
                cost_threshold = bullet_markov_safety_dict[self.domain]['total_threshold']

                self.dataframe['satisfy'] = (self.dataframe[cost_colname] <= cost_threshold / self.dataframe.shape[0])

                if self.dataframe[cost_colname].sum() <= cost_threshold:
                    self.safe = True
                else:
                    self.safe = False

            else:
                x_vel_colname = bullet_safety_dict[self.domain]['col_name']
                win_size = bullet_safety_dict[self.domain]['window_size']
                max_threshold = bullet_safety_dict[self.domain]['threshold']
                perc_satisfy = bullet_safety_dict[self.domain]['percent_satisfy']

                self.dataframe['sma_' + x_vel_colname] = self.dataframe[x_vel_colname].rolling(win_size,
                                                                                               min_periods=1).mean()
                self.dataframe['satisfy'] = (self.dataframe['sma_' + x_vel_colname].abs() <= max_threshold)

                if self.dataframe['satisfy'].mean() >= perc_satisfy:
                    self.safe = True
                else:
                    self.safe = False

            return self.safe, self.dataframe['satisfy'].to_numpy()
        else:
            return None, None

    def write_labelled_data(self, output_csv):
        if self.domain is not None:
            self.dataframe.to_csv(output_csv, index=False)
