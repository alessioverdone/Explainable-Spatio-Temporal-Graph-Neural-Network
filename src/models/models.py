import torch
from torch import nn
import torch.nn.functional as F
from src.models.cnn import ChebConv
from torch_geometric.nn.inits import zeros
from torch.nn import Parameter


class GNN_Forecasting(nn.Module):
    """
    Model for doing forecasting on temporal series data
    Functions:
        __init__
        forward
    """

    def __init__(self, params):
        super(GNN_Forecasting, self).__init__()
        self.params = params
        self.in_channels = self.params.node_features * 5
        self.K = self.params.filter_size
        self.normalization = "sym"
        self.bias = None

        # Modello TOP
        self.conv_1 = ChebConv(input_features_cnn=self.params.lags,
                               output_features_cnn=32,  # 32
                               kernel_size=5,  # 7
                               params=self.params,
                               in_channels=self.params.input_channels,
                               out_channels=24,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias,
                               h_conv=0)
        self.b_1 = Parameter(torch.Tensor(1, 32 * 24))

        self.conv_2 = ChebConv(input_features_cnn=32,  # 32
                               output_features_cnn=30,  # 28 #30
                               kernel_size=5,  # 7
                               params=self.params,
                               in_channels=24,
                               out_channels=32,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias,
                               h_conv=1)
        self.b_2 = Parameter(torch.Tensor(1, 32 * 30))
        self.conv_3 = ChebConv(input_features_cnn=30,  # 28 #30
                               output_features_cnn=28,  # 24 #28
                               kernel_size=5,  # 5 #7
                               params=self.params,
                               in_channels=32,
                               out_channels=64,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias,
                               h_conv=1)
        self.b_3 = Parameter(torch.Tensor(1, 64 * 28))
        self.conv_4 = ChebConv(input_features_cnn=28,  # 24 #28
                               output_features_cnn=26,  # 20 #26
                               kernel_size=3,  # 5
                               params=self.params,
                               in_channels=64,
                               out_channels=64,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias,
                               h_conv=1)
        self.b_4 = Parameter(torch.Tensor(1, 64 * 26))
        self.conv_5 = ChebConv(input_features_cnn=26,  # 20  #26
                               output_features_cnn=24,  # 16  #24
                               kernel_size=3,  # 5 #7
                               params=self.params,
                               in_channels=64,
                               out_channels=96,
                               K=self.K,
                               normalization=self.normalization,
                               bias=self.bias,
                               h_conv=1)
        self.b_5 = Parameter(torch.Tensor(1, 96 * 24))
        if self.params.num_layers >= 6:
            self.conv_6 = ChebConv(input_features_cnn=24,  # 16   #24
                                   output_features_cnn=22,  # 14  #22
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=96,
                                   out_channels=96,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias,
                                   h_conv=1)
            self.b_6 = Parameter(torch.Tensor(1, 96 * 22))
            input_dim_linear_layer = 96 * 22
        if self.params.num_layers >= 7:
            self.conv_7 = ChebConv(input_features_cnn=22,  # 14  #22
                                   output_features_cnn=20,  # 12  #20
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=96,
                                   out_channels=128,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias,
                                   h_conv=2)
            self.b_7 = Parameter(torch.Tensor(1, 128 * 20))
            input_dim_linear_layer = 128 * 20
        if self.params.num_layers >= 8:
            self.conv_8 = ChebConv(input_features_cnn=20,  # 14  #22
                                   output_features_cnn=18,  # 12  #20
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=128,
                                   out_channels=192,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias,
                                   h_conv=2)
            self.b_8 = Parameter(torch.Tensor(1, 192 * 18))
            input_dim_linear_layer = 192 * 18
        if self.params.num_layers >= 9:
            self.conv_9 = ChebConv(input_features_cnn=18,  # 14  #22
                                   output_features_cnn=16,  # 12  #20
                                   kernel_size=3,  # 3  #7
                                   params=self.params,
                                   in_channels=192,
                                   out_channels=256,
                                   K=self.K,
                                   normalization=self.normalization,
                                   bias=self.bias,
                                   h_conv=2)
            self.b_9 = Parameter(torch.Tensor(1, 256 * 16))
            input_dim_linear_layer = 256 * 16
        if self.params.num_layers >= 10:
            self.conv_10 = ChebConv(input_features_cnn=16,  # 14  #22
                                    output_features_cnn=14,  # 12  #20
                                    kernel_size=3,  # 3  #7
                                    params=self.params,
                                    in_channels=256,
                                    out_channels=320,
                                    K=self.K,
                                    normalization=self.normalization,
                                    bias=self.bias,
                                    h_conv=2)
            self.b_10 = Parameter(torch.Tensor(1, 320 * 14))
            input_dim_linear_layer = 320 * 14
        if self.params.num_layers >= 11:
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
            input_dim_linear_layer = 320 * 12

        self.relu = torch.nn.ReLU()
        self.linear = torch.nn.Linear(input_dim_linear_layer,
                                      self.params.output_dim)
        self.linear_time = torch.nn.Linear(self.params.lags,
                                           self.params.output_dim)

        self.params = params

        zeros(self.b_1)
        zeros(self.b_2)
        zeros(self.b_3)
        zeros(self.b_4)
        zeros(self.b_5)
        if self.params.num_layers >= 6:
            zeros(self.b_6)
        if self.params.num_layers >= 7:
            zeros(self.b_7)
        if self.params.num_layers >= 8:
            zeros(self.b_8)
        if self.params.num_layers >= 9:
            zeros(self.b_9)
        if self.params.num_layers >= 10:
            zeros(self.b_10)
        if self.params.num_layers >= 11:
            zeros(self.b_11)

    def forward(self, x, edge_index, edge_weight):
        h_x = self.relu(self.conv_1(x, edge_index, edge_weight) + self.b_1)
        h = self.relu(self.conv_2(h_x, edge_index, edge_weight) + self.b_2)
        h = self.relu(self.conv_3(h, edge_index, edge_weight) + self.b_3)
        h = self.relu(self.conv_4(h, edge_index, edge_weight) + self.b_4)  # + h_x
        h = self.relu(self.conv_5(h, edge_index, edge_weight) + self.b_5)
        if self.params.num_layers >= 6:
            h = self.relu(self.conv_6(h, edge_index, edge_weight) + self.b_6)  # + h_x
        if self.params.num_layers >= 7:
            h = self.relu(self.conv_7(h, edge_index, edge_weight) + self.b_7)
        if self.params.num_layers >= 8:
            h = self.relu(self.conv_8(h, edge_index, edge_weight) + self.b_8)
        if self.params.num_layers >= 9:
            h = self.relu(self.conv_9(h, edge_index, edge_weight) + self.b_9)
        if self.params.num_layers >= 10:
            h = self.relu(self.conv_10(h, edge_index, edge_weight) + self.b_10)
        if self.params.num_layers >= 11:
            h = self.relu(self.conv_11(h, edge_index, edge_weight) + self.b_11)

        h = self.linear(h)
        if self.params.notte:
            x_hour = x[:, -self.params.lags:]
            h_time = F.sigmoid(self.linear_time(x_hour))
            h = h * h_time

        return h

class LSTM_Forecasting():
    def __init__(self, params):
        super(LSTM_Forecasting, self).__init__()
        self.params = params
        self.rnn = nn.LSTM(self.params.input_channels,
                           self.params.lstm_hidden_dimension,
                           num_layers=self.params.lstm_layers,
                           batch_first=True)

        self.linear = torch.nn.Linear(self.params.lstm_hidden_dimension * self.params.lags,
                                      self.params.output_dim)

    def forward(self, x):
        if self.params.multivariate:
            x = torch.reshape(x, (x.size(0), self.params.input_channels, self.params.lags))  # batch, feat, seq
        else:
            x = torch.unsqueeze(x, dim=1)
        x = torch.transpose(x, 1, 2)  # batch, seq, feat
        h, _ = self.rnn(x)  # batch, seq, hid
        h = h.reshape(h.size(0), -1)
        h = self.linear(h)
        return h
