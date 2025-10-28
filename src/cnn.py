from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import OptTensor
from torch_geometric.utils import (add_self_loops, get_laplacian,
                                   remove_self_loops)
from torch.nn import Conv1d
import torch.nn.functional as F

from typing import Optional
from torch_geometric.nn.inits import zeros

import torch
from torch.nn import Parameter, init
from torch import Tensor
import math


class CausalConv1d(torch.nn.Conv1d):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 groups=1,
                 padding=0,
                 bias=True, h_conv=0):
        super(CausalConv1d, self).__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias)

        self.__padding = padding
        # self.__padding = (kernel_size - 1) * dilation
        # if h_conv==2:
        #     self.__padding = (kernel_size - 1) * dilation - 2

    def forward(self, input):
        input = F.pad(input, (self.__padding*2, 0))
        return super(CausalConv1d, self).forward(input)

class Conv_base(torch.nn.Module):
    def __init__(self, input_features_cnn, output_features_cnn, in_channels, out_channels, kernel_size, h_conv, params):
        super(Conv_base, self).__init__()
        self.params = params
        self.h_conv = h_conv

        kernel_size = kernel_size  # 7
        input_features_cnn = input_features_cnn  # 32
        self.in_channels = in_channels  # 128
        out_channels = out_channels  # 128
        output_features_cnn = output_features_cnn  # 32
        dilation = 1
        stride = 1
        padding = int(
            (stride * (output_features_cnn - 1) - input_features_cnn + (dilation * (kernel_size - 1) + 1)) / 2)
        self.conv1d_1 = CausalConv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding,
                                        dilation=dilation, stride=stride)


    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.conv1d_1.weight, a=math.sqrt(5))

        if self.conv1d_1.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.conv1d_1.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.conv1d_1.bias, -bound, bound)

    def forward(self, x_conv):
        h = torch.reshape(x_conv, (x_conv.shape[0], self.in_channels, -1))
        h = self.conv1d_1(h)
        h = torch.reshape(h, (h.shape[0], -1))
        return h


class ChebConv(MessagePassing):
    def __init__(self, input_features_cnn, output_features_cnn, kernel_size, params, in_channels: int,
                 out_channels: int, K: int,
                 normalization: Optional[str] = 'sym', bias: bool = True, h_conv=False,
                 **kwargs):
        kwargs.setdefault('aggr', 'add')
        super().__init__(**kwargs)

        assert K > 0
        assert normalization in [None, 'sym', 'rw'], 'Invalid normalization'

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalization = normalization
        self.lins = torch.nn.ModuleList(
            [Conv_base(input_features_cnn, output_features_cnn, in_channels, out_channels, kernel_size, h_conv, params)
             for _ in range(K)])

        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        zeros(self.bias)

    def __norm__(self, edge_index, num_nodes: Optional[int],
                 edge_weight: OptTensor, normalization: Optional[str],
                 lambda_max, dtype: Optional[int] = None,
                 batch: OptTensor = None):

        edge_index, edge_weight = remove_self_loops(edge_index, edge_weight)

        edge_index, edge_weight = get_laplacian(edge_index, edge_weight,
                                                normalization, dtype,
                                                num_nodes)

        if batch is not None and lambda_max.numel() > 1:
            lambda_max = lambda_max[batch[edge_index[0]]]

        edge_weight = (2.0 * edge_weight) / lambda_max
        edge_weight.masked_fill_(edge_weight == float('inf'), 0)

        # It causes problems in GNNExplainer evaluation
        # edge_index, edge_weight = add_self_loops(edge_index, edge_weight,
        #                                          fill_value=-1.,
        #                                          num_nodes=num_nodes)
        assert edge_weight is not None

        return edge_index, edge_weight

    def forward(self, x: Tensor, edge_index: Tensor,
                edge_weight: OptTensor = None, batch: OptTensor = None,
                lambda_max: OptTensor = None):
        """"""
        if self.normalization != 'sym' and lambda_max is None:
            raise ValueError('You need to pass `lambda_max` to `forward() in`'
                             'case the normalization is non-symmetric.')

        if lambda_max is None:
            lambda_max = torch.tensor(2.0, dtype=x.dtype, device=x.device)
        if not isinstance(lambda_max, torch.Tensor):
            lambda_max = torch.tensor(lambda_max, dtype=x.dtype,
                                      device=x.device)
        assert lambda_max is not None

        edge_index, norm = self.__norm__(edge_index, x.size(self.node_dim),
                                         edge_weight, self.normalization,
                                         lambda_max, dtype=x.dtype,
                                         batch=batch)

        Tx_0 = x
        Tx_1 = x  # Dummy.
        out = self.lins[0](Tx_0)

        # propagate_type: (x: Tensor, norm: Tensor)
        if len(self.lins) > 1:
            Tx_1 = self.propagate(edge_index, x=x, norm=norm, size=None)
            out = out + self.lins[1](Tx_1)

        for lin in self.lins[2:]:
            Tx_2 = self.propagate(edge_index, x=Tx_1, norm=norm, size=None)
            Tx_2 = 2. * Tx_2 - Tx_0
            out = out + lin.forward(Tx_2)
            Tx_0, Tx_1 = Tx_1, Tx_2

        if self.bias is not None:
            out += self.bias

        return out

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, K={len(self.lins)}, '
                f'normalization={self.normalization})')
