"""Exact text -> one vector per character. Sees no style information."""
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..data.charset import VOCAB


class ContentEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, dim, padding_idx=0)
        # bidirectional context lets a letter know its neighbours (needed for joins in cursive)
        self.rnn = nn.LSTM(dim, dim // 2, batch_first=True, bidirectional=True)

    def forward(self, text, lengths):
        e = self.embed(text)
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = pad_packed_sequence(self.rnn(packed)[0], batch_first=True, total_length=text.shape[1])
        return out + e        # the residual keeps character identity explicit
