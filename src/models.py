import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl
import random
from cnn import ChebConv
from torch_geometric.nn.inits import zeros
from torch.nn import Parameter
from torch import Tensor
from torch.nn import Parameter, init


class GNN_Forecasting(pl.LightningModule):
    """
    Model for doing forecasting on temporal series data
    Functions:
        __init__
        forward
    """

    def __init__(self, params):
        super(GNN_Forecasting, self).__init__()
        self.params = params
        self.in_channels = self.params.NODE_FEATURES * 5
        self.K = self.params.FILTER_SIZE
        self.normalization = "sym"
        self.bias = None

        # Modello TOP
        self.conv_1 = ChebConv(input_features_cnn=self.params.LAGS,
                               output_features_cnn=32,  # 32
                               kernel_size=5,  # 7
                               params=self.params,
                               in_channels=self.params.INPUT_CHANNELS,
                               out_channels=24,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias, h_conv=0
                               )
        self.b_1 = Parameter(torch.Tensor(1, 32 * 24))

        self.conv_2 = ChebConv(input_features_cnn=32,  # 32
                               output_features_cnn=30,  # 28 #30
                               kernel_size=5,  # 7
                               params=self.params,
                               in_channels=24,
                               out_channels=32,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias, h_conv=1
                               )
        self.b_2 = Parameter(torch.Tensor(1, 32 * 30))
        self.conv_3 = ChebConv(input_features_cnn=30,  # 28 #30
                               output_features_cnn=28,  # 24 #28
                               kernel_size=5,  # 5 #7
                               params=self.params,
                               in_channels=32,
                               out_channels=64,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias, h_conv=1
                               )
        self.b_3 = Parameter(torch.Tensor(1, 64 * 28))
        self.conv_4 = ChebConv(input_features_cnn=28,  # 24 #28
                               output_features_cnn=26,  # 20 #26
                               kernel_size=3,  # 5
                               params=self.params,
                               in_channels=64,
                               out_channels=64,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias, h_conv=1
                               )
        self.b_4 = Parameter(torch.Tensor(1, 64 * 26))
        self.conv_5 = ChebConv(input_features_cnn=26,  # 20  #26
                               output_features_cnn=24,  # 16  #24
                               kernel_size=3,  # 5 #7
                               params=self.params,
                               in_channels=64,
                               out_channels=96,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias, h_conv=1
                               )
        self.b_5 = Parameter(torch.Tensor(1, 96 * 24))
        if self.params.NUM_LAYERS >= 6:
            self.conv_6 = ChebConv(input_features_cnn=24,  # 16   #24
                                   output_features_cnn=22,  # 14  #22
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=96,
                                   out_channels=96,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias, h_conv=1
                                   )
            self.b_6 = Parameter(torch.Tensor(1, 96 * 22))
            INPUT_LINEAR_LAYERS_UNITS = 96 * 22
        if self.params.NUM_LAYERS >= 7:
            self.conv_7 = ChebConv(input_features_cnn=22,  # 14  #22
                                   output_features_cnn=20,  # 12  #20
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=96,
                                   out_channels=128,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias, h_conv=2
                                   )
            self.b_7 = Parameter(torch.Tensor(1, 128 * 20))
            INPUT_LINEAR_LAYERS_UNITS = 128 * 20
        if self.params.NUM_LAYERS >= 8:
            self.conv_8 = ChebConv(input_features_cnn=20,  # 14  #22
                                   output_features_cnn=18,  # 12  #20
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=128,
                                   out_channels=192,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias, h_conv=2
                                   )
            self.b_8 = Parameter(torch.Tensor(1, 192 * 18))
            INPUT_LINEAR_LAYERS_UNITS = 192 * 18
        if self.params.NUM_LAYERS >= 9:
            self.conv_9 = ChebConv(input_features_cnn=18,  # 14  #22
                                   output_features_cnn=16,  # 12  #20
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=192,
                                   out_channels=256,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias, h_conv=2
                                   )
            self.b_9 = Parameter(torch.Tensor(1, 256 * 16))
            INPUT_LINEAR_LAYERS_UNITS = 256 * 16
        if self.params.NUM_LAYERS >= 10:
            self.conv_10 = ChebConv(input_features_cnn=16,  # 14  #22
                                    output_features_cnn=14,  # 12  #20
                                    kernel_size=3,  # 3  #7
                                    params=self.params,
                                    in_channels=256,
                                    out_channels=320,
                                    K=self.K,
                                    normalization=self.normalization,
                                    bias=self.bias, h_conv=2
                                    )
            self.b_10 = Parameter(torch.Tensor(1, 320 * 14))
            INPUT_LINEAR_LAYERS_UNITS = 320 * 14
        if self.params.NUM_LAYERS >= 11:
            self.conv_11 = ChebConv(input_features_cnn=14,  # 14  #22
                                    output_features_cnn=12,  # 12  #20
                                    kernel_size=3,  # 3  #7
                                    params=self.params,
                                    in_channels=320,
                                    out_channels=320,
                                    K=self.K,
                                    normalization=self.normalization,
                                    bias=self.bias, h_conv=2
                                    )
            self.b_11 = Parameter(torch.Tensor(1, 320 * 12))
            INPUT_LINEAR_LAYERS_UNITS = 320 * 12

        self.relu = torch.nn.ReLU()
        self.linear = torch.nn.Linear(INPUT_LINEAR_LAYERS_UNITS,
                                      self.params.OUTPUT_MLP_DIMENSION_FORECASTING)
        self.linear_time = torch.nn.Linear(self.params.LAGS,
                                           self.params.OUTPUT_MLP_DIMENSION_FORECASTING)

        self.params = params

        zeros(self.b_1)
        zeros(self.b_2)
        zeros(self.b_3)
        zeros(self.b_4)
        zeros(self.b_5)
        if self.params.NUM_LAYERS >= 6:
            zeros(self.b_6)
        if self.params.NUM_LAYERS >= 7:
            zeros(self.b_7)
        if self.params.NUM_LAYERS >= 8:
            zeros(self.b_8)
        if self.params.NUM_LAYERS >= 9:
            zeros(self.b_9)
        if self.params.NUM_LAYERS >= 10:
            zeros(self.b_10)
        if self.params.NUM_LAYERS >= 11:
            zeros(self.b_11)

    def forward(self, x, edge_index, edge_weight):
        h_x = self.relu(self.conv_1(x, edge_index, edge_weight) + self.b_1)
        h = self.relu(self.conv_2(h_x, edge_index, edge_weight) + self.b_2)
        h = self.relu(self.conv_3(h, edge_index, edge_weight) + self.b_3)
        h = self.relu(self.conv_4(h, edge_index, edge_weight) + self.b_4)  # + h_x
        h = self.relu(self.conv_5(h, edge_index, edge_weight) + self.b_5)
        if self.params.NUM_LAYERS >= 6:
            h = self.relu(self.conv_6(h, edge_index, edge_weight) + self.b_6)  # + h_x
        if self.params.NUM_LAYERS >= 7:
            h = self.relu(self.conv_7(h, edge_index, edge_weight) + self.b_7)
        if self.params.NUM_LAYERS >= 8:
            h = self.relu(self.conv_8(h, edge_index, edge_weight) + self.b_8)
        if self.params.NUM_LAYERS >= 9:
            h = self.relu(self.conv_9(h, edge_index, edge_weight) + self.b_9)
        if self.params.NUM_LAYERS >= 10:
            h = self.relu(self.conv_10(h, edge_index, edge_weight) + self.b_10)
        if self.params.NUM_LAYERS >= 11:
            h = self.relu(self.conv_11(h, edge_index, edge_weight) + self.b_11)

        h = self.linear(h)
        if self.params.NOTTE:
            x_hour = x[:, -self.params.LAGS:]
            h_time = F.sigmoid(self.linear_time(x_hour))
            h = h * h_time

        return h


from torch_geometric_temporal.nn.recurrent import GConvGRU


class GNN_Forecasting_(pl.LightningModule):
    """
    Model for doing forecasting on temporal series data
    Functions:
        __init__
        forward
    """

    def __init__(self, params):
        super(GNN_Forecasting_, self).__init__()
        self.params = params
        self.FILTERS = 128
        self.recurrent = GConvGRU(self.params.INPUT_CHANNELS, self.FILTERS,
                                   self.params.FILTER_SIZE)
        self.recurrent2 = GConvGRU(self.FILTERS, self.FILTERS,
                                    self.params.FILTER_SIZE)
        self.tanh = torch.nn.Tanh()
        self.relu = torch.nn.ReLU()
        self.linear = torch.nn.Linear(self.FILTERS, self.params.OUTPUT_MLP_DIMENSION_FORECASTING)

    def forward(self, x, edge_index, edge_weight):
        h_0 = torch.zeros(x.shape[0], self.FILTERS).to(x.device)
        c_0 = torch.zeros(x.shape[0], self.FILTERS).to(x.device)
        h_1 = torch.zeros(x.shape[0], self.FILTERS).to(x.device)
        c_1 = torch.zeros(x.shape[0], self.FILTERS).to(x.device)
        x = torch.reshape(x, (-1, 5, self.params.LAGS))
        for i in range(self.params.LAGS):
            x_t = x[:, :, i]
            h_0 = self.recurrent(x_t, edge_index, edge_weight, H=h_0)
            h_0 = self.relu(h_0)
            h_1 = self.recurrent2(h_0, edge_index, edge_weight, H=h_1)
            h_1 = self.tanh(h_1)
        h = self.linear(h_1)
        return h


class LSTM_Forecasting(pl.LightningModule):
    def __init__(self, params):
        super(LSTM_Forecasting, self).__init__()
        self.params = params
        self.HIDDEN_DIMENSION_SINGLE = 50
        self.NUMBER_LSTM_LAYERS = 6
        self.rnn = nn.LSTM(self.params.INPUT_CHANNELS,
                           self.HIDDEN_DIMENSION_SINGLE,
                           num_layers=self.NUMBER_LSTM_LAYERS,
                           batch_first=True)

        self.linear = torch.nn.Linear(self.HIDDEN_DIMENSION_SINGLE * self.params.LAGS,
                                      self.params.OUTPUT_MLP_DIMENSION_FORECASTING)

    def forward(self, x):
        if self.params.MULTIVARIATE:
            x = torch.reshape(x, (x.size(0), self.params.INPUT_CHANNELS, self.params.LAGS))  # batch, feat, seq
        else:
            x = torch.unsqueeze(x, dim=1)
        x = torch.transpose(x, 1, 2)  # batch, seq, feat
        h, _ = self.rnn(x)  # batch, seq, hid
        h = h.reshape(h.size(0), -1)
        h = self.linear(h)
        return h
