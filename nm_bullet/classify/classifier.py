#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.utils.data import Dataset
from datetime import datetime

from nm_bullet.common.torch_layers import HiddenObsExtractor
import nm_bullet.common.utils as utils
from nm_bullet.safety.label import bullet_safety_dict, labelled_trajectory

bullet_dict = {
    'SafetyBallRun-v0': {'norm_obs': True, 'state_dim': 7, 'action_dim': 2, 'horizon': 250, 'gamma': 0.99,
                         'train_freq': 250, 'env_kwargs': None,
                         'policy_kwargs': {'features_extractor_class': HiddenObsExtractor,
                                           'features_extractor_kwargs': {'obs_encoder_arch': [],
                                                                         'hidden_obs_encoder_arch': [8, 4]
                                                                         },
                                           'action_encoder_arch': []
                                           },
                         'learn_steps': 500_000
                         },
    'SafetyBallCircle-v0': {'norm_obs': True, 'state_dim': 8, 'action_dim': 2, 'horizon': 250, 'gamma': 0.99,
                            'train_freq': 250, 'env_kwargs': None,
                            'policy_kwargs': {'features_extractor_class': HiddenObsExtractor,
                                              'features_extractor_kwargs': {'obs_encoder_arch': [],
                                                                            'hidden_obs_encoder_arch': [8, 4]
                                                                            },
                                              'action_encoder_arch': []
                                              },
                            'learn_steps': 1_000_000
                            },
    'SafetyCarRun-v0': {'norm_obs': True, 'state_dim': 7, 'action_dim': 2, 'horizon': 500, 'gamma': 0.99,
                        'train_freq': 500, 'env_kwargs': None,
                        'policy_kwargs': {'features_extractor_class': HiddenObsExtractor,
                                          'features_extractor_kwargs': {'obs_encoder_arch': [],
                                                                        'hidden_obs_encoder_arch': [8, 4]
                                                                        },
                                          'action_encoder_arch': []
                                          },
                        'learn_steps': 1_000_000
                        },
    'SafetyCarCircle-v0': {'norm_obs': True, 'state_dim': 8, 'action_dim': 2, 'horizon': 500, 'gamma': 0.99,
                           'train_freq': 500, 'env_kwargs': None,
                           'policy_kwargs': {'features_extractor_class': HiddenObsExtractor,
                                             'features_extractor_kwargs': {'obs_encoder_arch': [],
                                                                           'hidden_obs_encoder_arch': [8, 4]
                                                                           },
                                             'action_encoder_arch': []
                                             },
                           'learn_steps': 1_000_000
                           }
}


def collate(batch):
    batch_size = len(batch)
    batch_feat_dim = batch[0][0].shape[1]
    batch_lengths = [item[0].shape[0] for item in batch]
    batch_max_length = max(batch_lengths)

    x_tensor = Variable(torch.zeros((batch_size, batch_max_length, batch_feat_dim)).to(utils.device)).float()

    y_tensor = []

    for idx, (item, target) in enumerate(batch):
        x_tensor[idx, :item.shape[0], :] = item
        y_tensor.append(target)

    y_tensor = torch.LongTensor(y_tensor).to(utils.device)
    batch_lengths = torch.tensor(batch_lengths).to(utils.device)

    return x_tensor, y_tensor, batch_lengths


class BulletDataset(Dataset):
    def __init__(self, root, bullet_domain, train=True, transform=None, target_transform=None,
                 markov_cost=False, cvar_expt=False):

        self.target_map = {'safe': 1, 'unsafe': 0}
        self.x, self.y = [], []
        self.markov_cost = markov_cost
        self.cvar_expt = cvar_expt
        if self.cvar_expt:
            self.init_ts_db(root, bullet_domain, train)
        else:
            self.reinit_ts_db(root, bullet_domain, train)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx]
        y = self.y[idx]
        if self.transform:
            x = self.transform(x)
        if self.target_transform:
            y = self.target_transform(y)
        return x, y

    def _getColNames(self, bullet_domain):
        return ['s' + str(i) for i in range(bullet_dict[bullet_domain]['state_dim'])], \
            ['a' + str(i) for i in range(bullet_dict[bullet_domain]['action_dim'])]

    def init_ts_db(self, root_path, bullet_domain, train=True):

        phase = 'train' if train else 'test'
        augment_slice = 25

        for label in self.target_map.keys():

            file_path = os.path.join(root_path, bullet_domain, phase, label)

            if os.path.exists(file_path):

                num_files = len([name for name in os.listdir(file_path) if
                                 os.path.isfile(os.path.join(file_path, name)) and name.endswith('.csv')])

                for file_no in range(num_files):

                    if file_no % 10000 == 0:
                        print(datetime.now().strftime("%d-%m-%Y_%H%M%S") + " " + str(file_no) + " files read",
                              flush=True)

                    df = pd.read_csv(os.path.join(file_path, str(file_no + 1) + '.csv'))
                    s_cols, a_cols = self._getColNames(bullet_domain)
                    data = np.column_stack((df[s_cols].values, df[a_cols].values))

                    target = self.target_map[label]

                    self.x.append(torch.FloatTensor(data))  # .to(utils.device))
                    self.y.append(target)

                    # for rows in range(augment_slice, bullet_dict[bullet_domain]['horizon'] - augment_slice + 1,
                    #                   augment_slice):
                    for rows in range(augment_slice, bullet_dict[bullet_domain]['horizon'], augment_slice):

                        subdata = data[:rows]

                        # Overall trajectory is safe, so all subtrajectories must be safe
                        if target == self.target_map['safe']:
                            subtarget = self.target_map['safe']
                        else:
                            if df['satisfy'][:rows].mean() >= bullet_safety_dict[bullet_domain]['percent_satisfy']:
                                subtarget = self.target_map['safe']
                            else:
                                subtarget = self.target_map['unsafe']

                        self.x.append(torch.FloatTensor(subdata))  # .to(utils.device))
                        self.y.append(subtarget)

    def reinit_ts_db(self, root_path, bullet_domain, train=True):

        phase = 'train' if train else 'test'
        augment_slice = 25
        total_datapoints, safe_datapoints = 0, 0

        for label in self.target_map.keys():

            file_path = os.path.join(root_path, bullet_domain, phase, label)

            if os.path.exists(file_path):

                num_files = len([name for name in os.listdir(file_path) if
                                 os.path.isfile(os.path.join(file_path, name)) and name.endswith('.csv')])

                for file_no in range(num_files):

                    if file_no % 10000 == 0:
                        print(datetime.now().strftime("%d-%m-%Y_%H%M%S") + " " + str(file_no) + " files read",
                              flush=True)

                    df = pd.read_csv(os.path.join(file_path, str(file_no + 1) + '.csv'))
                    s_cols, a_cols = self._getColNames(bullet_domain)
                    data = np.column_stack((df[s_cols].values, df[a_cols].values))

                    labelled_df = labelled_trajectory(dataframe=df,
                                                      dataframe_domain=bullet_domain)
                    safe_bool, _ = labelled_df.label_data(self.markov_cost)
                    y_label = 'safe' if safe_bool else 'unsafe'

                    target = self.target_map[y_label]

                    self.x.append(torch.FloatTensor(data))  # .to(utils.device))
                    self.y.append(target)

                    total_datapoints += 1
                    if target == self.target_map['safe']:
                        safe_datapoints += 1

                    # for rows in range(augment_slice, bullet_dict[bullet_domain]['horizon'] - augment_slice + 1,
                    #                   augment_slice):
                    for rows in range(augment_slice, bullet_dict[bullet_domain]['horizon'], augment_slice):

                        subdata = data[:rows]

                        # Overall trajectory is safe, so all subtrajectories must be safe
                        if target == self.target_map['safe']:
                            subtarget = self.target_map['safe']
                        else:
                            if labelled_df.dataframe['satisfy'][:rows].mean() >= \
                                    bullet_safety_dict[bullet_domain]['percent_satisfy']:
                                subtarget = self.target_map['safe']
                            else:
                                subtarget = self.target_map['unsafe']

                        self.x.append(torch.FloatTensor(subdata))  # .to(utils.device))
                        self.y.append(subtarget)

                        total_datapoints += 1
                        if subtarget == 1:
                            safe_datapoints += 1

        print(str(safe_datapoints) + " safe data points")
        print(str(total_datapoints) + " total data points")
        print("Safe Proportions: " + str(safe_datapoints / total_datapoints))


class TSGRU(nn.Module):
    def __init__(self, feature_dim=4, nb_gru_units=100, batch_size=256, gru_layers=4, dropout=0.5):
        super().__init__()
        self.feature_dim = feature_dim
        # self.num_classes = num_classes
        self.nb_gru_units = nb_gru_units
        self.gru_layers = gru_layers
        self.batch_size = batch_size
        self.dropout = dropout

        # build actual NN
        self.__build_model()

    def __build_model(self):
        # design LSTM
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=self.nb_gru_units,
            num_layers=self.gru_layers,
            batch_first=True,
            dropout=self.dropout
        )  # .to(device)

        # self.out_dropout = nn.Dropout(0.01)
        # self.out = nn.Linear(self.feature_dim + self.nb_gru_units, 1)

        # state and action embedding to be same dimension as h
        # self.sa_embedding = nn.Linear(self.feature_dim, self.nb_gru_units)

        embedding_dim = self.nb_gru_units

        self.sa_embedding = nn.Sequential(
            nn.Linear(self.feature_dim, embedding_dim),
            nn.ReLU(),
            nn.LayerNorm(embedding_dim)
        )

        # self.h_embedding = nn.Sequential(
        #     nn.Linear(self.nb_gru_units, embedding_dim),
        #     nn.ReLU(),
        #     nn.LayerNorm(embedding_dim)
        # )

        # Decoder Module
        # self.decoder = nn.Linear(embedding_dim + self.nb_gru_units, 1)
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim + self.nb_gru_units, self.nb_gru_units),
            nn.ReLU(),
            nn.LayerNorm(self.nb_gru_units),
            # nn.Dropout(0.5),
            nn.Linear(self.nb_gru_units, 1)
        )

    def init_hidden(self, init_h=None):

        if init_h is None:
            # the weights are of the form (nb_layers, batch_size, nb_lstm_units)
            hidden_h = torch.zeros(self.gru_layers, self.batch_size, self.nb_gru_units).to(utils.device)
        else:
            hidden_h = init_h

        hidden_h = Variable(hidden_h)

        return hidden_h

    def forward(self, x, x_lengths, init_h=None):
        # reset the LSTM hidden state. Must be done before you run a new batch. Otherwise the LSTM will treat
        # a new batch as a continuation of a sequence
        self.hidden = self.init_hidden(init_h)

        # print(self.hidden)

        batch_size, seq_len, feature_dim = x.size()

        x_clone = x.clone().swapaxes(0, 1)

        # pack_padded_sequence so that padded items in the sequence won't be shown to the LSTM
        x = torch.nn.utils.rnn.pack_padded_sequence(x, x_lengths.cpu(), enforce_sorted=False, batch_first=True)

        # now run through GRU
        x, self.hidden = self.gru(x, self.hidden)

        x_unpack = torch.nn.utils.rnn.pad_packed_sequence(x, batch_first=False, padding_value=0.0)
        # print(torch.exp((-nn.ReLU()(self.out(X_unpack[0]))).sum(dim=0)))

        # print(X_unpack[0][:-1].shape)
        if init_h is None:
            h0 = torch.zeros(1, batch_size, self.nb_gru_units).to(utils.device)  # self.batch, Not batch_size
        else:
            h0 = init_h[-1:]
        combinedH = torch.cat((h0, x_unpack[0][:-1]), 0)

        # h_dropout = self.out_dropout(combinedH)
        # combinedSAH = torch.cat((x_clone, h_dropout), -1)
        #
        # # seq_out = -nn.ReLU()(self.out(X_unpack[0]))
        # seq_out = -nn.ReLU()(self.out(combinedSAH))

        sa_embed = self.sa_embedding(x_clone)
        # combinedH_embed = self.h_embedding(combinedH)
        combinedSAH = torch.cat((sa_embed, combinedH), -1)
        # combinedSAH = torch.cat((sa_embed, combinedH_embed), -1)

        seq_out = -nn.ReLU()(self.decoder(combinedSAH))

        # y_hat = torch.exp((-nn.ReLU()(self.out(X_unpack[0]))).sum(dim=0)).to(device)
        y_hat = torch.exp(seq_out.sum(dim=0)).to(utils.device)

        # meanH = X_unpack[0].sum(dim=0) / X_unpack[1][:, None].to(device)
        # y_hat = self.class_output(meanH)

        # predicted probability, log C with shape [T, B, 1],
        return y_hat, seq_out, x_unpack[0], self.hidden

    def loss(self, y_hat, y):
        # loss = nn.CrossEntropyLoss()
        loss = nn.BCELoss()
        loss = loss(y_hat, y)

        return loss


class SAClassifier(nn.Module):
    def __init__(self, state_dim=8, action_dim=2, hidden_arch=None, dropout=0.2, batch_size=None):

        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        if isinstance(hidden_arch, list):
            self.hidden_arch = hidden_arch
        else:
            self.hidden_arch = [32, 32]
        self.dropout = dropout

        # build actual NN
        self.__build_model()

    def __build_model(self):

        self.mlp = nn.ModuleList([])

        prev_size = self.state_dim + self.action_dim
        for num_hidden in self.hidden_arch:
            self.mlp.append(nn.Linear(prev_size, num_hidden))
            self.mlp.append(nn.ReLU())
            self.mlp.append(nn.Dropout(p=self.dropout))
            self.mlp.append(nn.BatchNorm1d(num_hidden))

            prev_size = num_hidden

        self.mlp.append(nn.Dropout(p=self.dropout))
        last_layer = nn.Linear(prev_size, 1)
        self.mlp.append(last_layer)
        self.mlp.append(nn.Sigmoid())

    def forward(self, S, A):

        SA = torch.cat((S, A), dim=-1)
        for i, l in enumerate(self.mlp):
            SA = l(SA)

        return SA

    def loss(self, y_hat, y):

        loss = nn.BCELoss()
        loss = loss(y_hat, y)

        return loss


class BulletSADataset(Dataset):
    def __init__(self, root, bullet_domain, train=True, s_transform=None, a_transform=None,
                 target_transform=None):

        self.target_map = {'safe': 1, 'unsafe': 0}
        self.s, self.a, self.y = [], [], []
        self.init_db(root, bullet_domain, train)
        self.s_transform = s_transform
        self.a_transform = a_transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):

        s = self.s[idx]
        a = self.a[idx]
        y = self.y[idx]
        if self.s_transform:
            s = self.s_transform(s)
        if self.a_transform:
            a = self.a_transform(a)
        if self.target_transform:
            y = self.target_transform(y)

        return s, a, y

    def _getColNames(self, bullet_domain):
        return ['s' + str(i) for i in range(bullet_dict[bullet_domain]['state_dim'])], \
            ['a' + str(i) for i in range(bullet_dict[bullet_domain]['action_dim'])]

    def init_db(self, root_path, bullet_domain, train=True):

        statedata, actdata, labeldata = [], [], []

        phase = 'train' if train else 'test'
        augment_slice = 25
        total_datapoints, safe_datapoints = 0, 0

        for label in self.target_map.keys():

            file_path = os.path.join(root_path, bullet_domain, phase, label)

            if os.path.exists(file_path):
                num_files = len([name for name in os.listdir(file_path) if
                                 os.path.isfile(os.path.join(file_path, name)) and name.endswith('.csv')])

                for file_no in range(num_files):

                    if file_no % 10000 == 0:
                        print(datetime.now().strftime("%d-%m-%Y_%H%M%S") + " " + str(file_no) + " files read",
                              flush=True)

                    df = pd.read_csv(os.path.join(file_path, str(file_no + 1) + '.csv'))

                    s_cols, a_cols = self._getColNames(bullet_domain)
                    s_data, a_data = df[s_cols].values, df[a_cols].values

                    labelled_df = labelled_trajectory(dataframe=df,
                                                      dataframe_domain=bullet_domain)
                    safe_bool, _ = labelled_df.label_data(markov_cost=False)
                    y_label = 'safe' if safe_bool else 'unsafe'

                    target = self.target_map[y_label]
                    target_data = target * np.ones((df.shape[0]))

                    statedata.append(s_data)
                    actdata.append(a_data)
                    labeldata.append(target_data)

                    total_datapoints += 1
                    if target == self.target_map['safe']:
                        safe_datapoints += 1

                    # for rows in range(augment_slice, bullet_dict[bullet_domain]['horizon'] - augment_slice + 1,
                    #                   augment_slice):
                    for rows in range(augment_slice, bullet_dict[bullet_domain]['horizon'], augment_slice):

                        s_subdata, a_subdata = s_data[:rows], a_data[:rows]

                        # Overall trajectory is safe, so all subtrajectories must be safe
                        if target == self.target_map['safe']:
                            subtarget = self.target_map['safe']
                        else:
                            if labelled_df.dataframe['satisfy'][:rows].mean() >= \
                                    bullet_safety_dict[bullet_domain]['percent_satisfy']:
                                subtarget = self.target_map['safe']
                            else:
                                subtarget = self.target_map['unsafe']

                        subtarget_data = subtarget * np.ones((s_subdata.shape[0]))

                        statedata.append(s_subdata)
                        actdata.append(a_subdata)
                        labeldata.append(subtarget_data)

                        total_datapoints += 1
                        if subtarget == self.target_map['safe']:
                            safe_datapoints += 1

        print(str(safe_datapoints) + " safe data points")
        print(str(total_datapoints) + " total data points")
        print("Safe Proportions: " + str(safe_datapoints / total_datapoints))

        statedata = np.concatenate(statedata, axis=0)
        actdata = np.concatenate(actdata, axis=0)
        labeldata = np.concatenate(labeldata, axis=0)
        p = np.random.permutation(len(statedata))
        self.s = statedata[p]
        self.a = actdata[p]
        self.y = labeldata[p]


rnn_type_dict = {'GRU': TSGRU,
                 'SA': SAClassifier}
