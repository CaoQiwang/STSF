"""Same inputs and readout as the LSTM baseline, using a gated recurrent unit."""
from torch import nn
from LSTM.model import Recurrent

class GRU(Recurrent):
    cell=nn.GRU
