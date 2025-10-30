import torch
import random
import numpy as np

from src.config import Hyperparameters
from src.dataset import DataModule
from src.models.models import GNN_Forecasting
from src.utils import update_params
from src.train import train

# Import configuration
params = Hyperparameters()

if params.reproducible:
    torch.manual_seed(params.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed(params.seed)
    random.seed(params.seed)
    np.random.seed(params.seed)
    torch.use_deterministic_algorithms(False)

# Import data
data_module = DataModule(params)

# Update configuration
params = update_params(data_module, params)

# Model
model = GNN_Forecasting(params).to(params.device)
# params_dict = get_hyperparams_dict(params)

# Train
model, history = train(params, data_module, model, params.device)




