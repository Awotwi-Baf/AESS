"""
GRU Model for Time Series Prediction

Drop-in alternative to models/lstm_model.py for GPS+IMU sensor fusion,
explored per the request to evaluate architectures other than LSTM for
Challenge 1's sensor-validation regressor.

Same interface as LSTMModel (same constructor args, same forward()
input/output shapes, same get_weights/set_weights/count_parameters) so it
can be swapped in via MODEL_PATH/MODEL_CLASS in a config file without
touching the training or inference pipeline.

WHY GRU, SPECIFICALLY: a GRU has 3 gates (reset, update) and no separate
cell state, vs. an LSTM's 4 gates (input, forget, output, cell) and two
recurrent states (h, c). That's roughly 25% fewer recurrent-layer
parameters for the same hidden_size, with usually-comparable accuracy on
short sequences -- a reasonable "lighter, same shape" swap for a
resource-constrained, real-time avionics deployment.

KNOWN LIMITATION THIS SWAP DOES NOT FIX: both architectures are trained on
the same objective (predict next timestep from recent history), so both
share the same structural blind spot to a slow, locally-smooth position
drift -- see challenge1_solution/gps_sensor_validator.py's audit notes.
Changing the recurrent cell type changes efficiency, not what the model is
blind to; that requires a different detection mechanism (e.g. an
absolute-reference check), not a different architecture for this one.
"""
import torch
import torch.nn as nn


class GRUModel(nn.Module):
    """
    GRU-based model for time series prediction. Same shape and usage as
    LSTMModel -- see models/lstm_model.py's own template docstring for the
    "create your own model" convention this follows.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = None,
        dropout: float = 0.2
    ):
        """
        Initialize GRU model.

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in the GRU
            num_layers: Number of GRU layers
            output_size: Number of output features (default: same as input)
            dropout: Dropout rate
        """
        super(GRUModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size or input_size
        self.dropout = dropout

        # GRU layer -- same role as the LSTM layer in lstm_model.py, one
        # recurrent state (h) instead of two (h, c)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Fully connected head -- identical to LSTMModel's, so any
        # difference in behavior comes from the recurrent layer, not the head
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, self.output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)

        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # GRU forward pass -- only one hidden state to carry (no cell state)
        gru_out, h_n = self.gru(x)

        # Use the last hidden state, same as LSTMModel's h_n[-1]
        last_hidden = h_n[-1]

        # Fully connected layers
        out = self.fc(last_hidden)

        return out

    def get_weights(self):
        """Get model weights as state dict"""
        return self.state_dict()

    def set_weights(self, weights):
        """Set model weights from state dict"""
        self.load_state_dict(weights)

    def count_parameters(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
