import numpy as np

from utils import *
from models import *
from train import *
import time
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import WandbLogger
from time import strftime
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

# System hyperparameters
class HyperParameters():
    NAME_PROJECT = 'Prova'
    NAME_RUN = 'Run_' + strftime("%d/%m/%y") + '_' + strftime("%H:%M:%S")

    # Training parameters
    BATCH_SIZE = 16  # da 28 a 39 non funziona se REPRODUCIBILE=False
    EPOCHS = 100
    LR = 1e-3  # 1e-4
    DECAY_LR = 0.9
    LR_PATIENCE = 3
    LAGS = 24
    PREDICTION_WINDOW = 24
    NUM_STATION = 0
    LEN_TRAIN = 0
    LEN_VAL = 0
    LEN_TEST = 0
    NUM_LAYERS = 9
    INPUT_CHANNELS = 5

    # Model Parameters
    GNN_MODEL = "GNN_CNN"
    NODE_FEATURES = LAGS  # LAGS  # 32
    FILTER_SIZE = 2  # 3 top

    # MLP Parameters
    OUTPUT_MLP_DIMENSION_FORECASTING = PREDICTION_WINDOW

    # Use case
    FORECASTING = False
    MULTIVARIATE = False

    # Training
    SAVE_IMGS = False
    DEBUG = False
    REPRODUCIBLE = False
    SEED = 42
    NUM_GPUS = 1 if torch.cuda.is_available() else 0
    if NUM_GPUS == 1:
        DEVICE = "cuda"
    else:
        DEVICE = "cpu"
    NUM_WORKERS = 2  # multiprocessing.cpu_count()
    FAST_DEV_RUN = False
    LOGGER = False
    BAR_REFRESH_RATE = 1
    GRADIENT_CLIP = 0
    ACCUMULATE_GRADIENT_BATCHES = 1
    LIMIT_TRAIN_BATCHES = 1.0  # 1.0 # 1500
    LIMIT_VAL_BATCHES = 1.0  # 1.0 # 400
    LIMIT_TEST_BATCHES = 1.0
    INIT_LIMIT_TS = 0
    END_LIMIT_TS = 2160  # 8640 # 2160
    ONLY_DAY_VALUES = False
    AUTO_LR_FIND = False
    CHECK_VAL_EVERY_N_EPOCH = 5

    # Dataset
    DATA_MAP1 = {'PV4': 'H:\Il mio Drive\PhD ICT\Data\Generated_time_series_output_with_weigth_light_multivariate'
                        '.json',
                 'PV31': 'H:\Il mio Drive\PhD ICT\Data\Generated_time_series_output_with_weigth_multivariate_T50'
                         '.json',
                 'PV31T': 'H:\Il mio Drive\PhD ICT\Data\Generated_time_series_output_31_with_weigth_multivariate_and_time'  # 
                          '.json',
                 'PV10': 'H:\Il mio Drive\PhD ICT\Data\Real_time_series_output_3Months_with_weigth_multivariate_T150.json'}

    # Dataset
    DATA_MAP2 = {'PV4': 'G:\Il mio Drive\PhD ICT\Data\Generated_time_series_output_with_weigth_light_multivariate'
                        '.json',
                 'PV31': 'G:\Il mio Drive\PhD ICT\Data\Generated_time_series_output_with_weigth_multivariate_T50'
                         '.json',
                 'PV31T': 'G:\Il mio Drive\PhD ICT\Data\Generated_time_series_output_31_with_weigth_multivariate_and_time'
                          '.json',
                 'PV10': 'G:\Il mio Drive\PhD ICT\Data\Real_time_series_output_3Months_with_weigth_multivariate_T150.json'}

    # Path
    PATH_DATASET = DATA_MAP2['PV4']

    # Other
    NOTES = ""
    NOTTE = False


params = HyperParameters()
results = []

###################  EXPERIMENT SETUP #################################################################################
params.DEBUG = False
params.NAME_PROJECT = 'TEST_GNN_CNN'
params.EPOCHS = 500
params.GNN_MODEL = "GNN"

# Window
in_ws = 24
params.LAGS = in_ws
out_win = 24
params.PREDICTION_WINDOW = out_win
params.OUTPUT_MLP_DIMENSION_FORECASTING = out_win

# Task
params.FORECASTING = True
params.MULTIVARIATE = True

# Dataset
db = 'PV31T'
params.PATH_DATASET = params.DATA_MAP1[db]
# params.PATH_DATASET = 'H:\Il mio Drive\PhD ICT\Data\Generated_time_series_output_29_with_weigth_multivariate_and_time.json'


# Runs
RUNS = 1
params.REPRODUCIBLE = True
params.EXP_NAME = get_run_name(db, in_ws, out_win, params)
params.LOGGER = False
#######################################################################################################################

if params.DEBUG:
    params.EPOCHS = 6
    params.LIMIT_TRAIN_BATCHES = 5
    params.LIMIT_VAL_BATCHES = 5
    params.LIMIT_TEST_BATCHES = 5
    params.LOGGER = False


# seed = random.randint(1,10000)
# IN_WS = [8, 12, 24, 32, 48]
# OUT_WS = [24,36,48,60,72]

time_list = []
for i in range(RUNS):
        if params.REPRODUCIBLE:
            torch.manual_seed(params.SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.cuda.manual_seed(params.SEED)
            random.seed(params.SEED)
            np.random.seed(params.SEED)
            seed_everything(params.SEED)
            torch.use_deterministic_algorithms(True)
        # torch.backends.cudnn.deterministic = False è lui a causare l'errore
        else:
            seed = random.randint(1, 10000)
            params.SEED = seed
            torch.manual_seed(params.SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.cuda.manual_seed(params.SEED)
            random.seed(params.SEED)
            np.random.seed(params.SEED)
            seed_everything(params.SEED)
            torch.use_deterministic_algorithms(True)


        start = time.time()
        data_module = DataModule(params)
        params.NUM_STATION = data_module.num_station
        params.LEN_TRAIN, params.LEN_VAL, params.LEN_TEST = data_module.get_len_loader()
        print(params.LEN_TRAIN, params.LEN_VAL, params.LEN_TEST)
        print('Number of station: ', str(params.NUM_STATION))
        params.NAME_RUN = params.EXP_NAME + '__' + strftime("%d/%m/%y") + '_' + strftime("%H:%M:%S")
        print("Run name: ", params.NAME_RUN)
        model = TrainingModule(params)
        params_dict = get_hyperparams_dict(params)
        checkpoint_callback = ModelCheckpoint(dirpath="checkpoints", save_top_k=1, monitor="val_loss_FM_power")
        early_stop_callback = EarlyStopping(monitor="val_loss_FM_power", patience=10, verbose=False,
                                            mode="min")
        # LOAD_PATH = r'H:\Il mio Drive\PhD ICT\Code\Fase_2\Projects\test_xai\test_8\checkpoints\epoch=174-step=8224.ckpt'
        # model = TrainingModule.load_from_checkpoint(LOAD_PATH, params=params)
        # Logger
        if params.LOGGER:
            wandb.login()
            wandb.init(project=params.NAME_PROJECT, name=params.NAME_RUN, entity="alessio_v", config=params_dict)
            params.LOGGER = WandbLogger(log_model=False)
            # wandb_logger.watch(model, log_freq=100)  # log='gradients',

        trainer = pl.Trainer(
            max_epochs=params.EPOCHS,
            fast_dev_run=params.FAST_DEV_RUN,
            logger=params.LOGGER,
            progress_bar_refresh_rate=params.BAR_REFRESH_RATE,
            gpus=params.NUM_GPUS,
            gradient_clip_val=params.GRADIENT_CLIP,
            check_val_every_n_epoch=params.CHECK_VAL_EVERY_N_EPOCH,
            accumulate_grad_batches=params.ACCUMULATE_GRADIENT_BATCHES,
            limit_train_batches=params.LIMIT_TRAIN_BATCHES,
            limit_val_batches=params.LIMIT_VAL_BATCHES,
            limit_test_batches=params.LIMIT_TEST_BATCHES,
            auto_lr_find=params.AUTO_LR_FIND, callbacks=[early_stop_callback]
            # precision=32
            # deterministic=True
        )

        # LOAD_PATH = r'H:\Il mio Drive\PhD ICT\Code\Fase_2\Projects\test_architettura_2\test_16\checkpoints\epoch=194-step=18134-v1.ckpt'  #BS=64, FS=2, EP=4
        # model = TrainingModule.load_from_checkpoint(LOAD_PATH, params=params)
        # trainer.test(model, data_module)
        # trainer.tune(model, data_module)
        trainer.fit(model, data_module)
        loss_dict = trainer.test(model, data_module)
        results.append(loss_dict[0])
        if params.LOGGER: wandb.finish()
        end = time.time()
        total_time = (end - start) / 60
        print('Total time of training: ', str(total_time))
        time_list.append(total_time)
        val_loss_trend = model.val_loss_during_training
        print(model.val_loss_during_training)
        axis_time = plot_and_save_loss(val_loss_trend, total_time, params)
        #plt.show()
        final_tensor = torch.zeros(2,len(val_loss_trend))
        final_tensor[0,:] = torch.tensor(val_loss_trend)
        final_tensor[1,:] = torch.tensor(axis_time)
        torch.save(final_tensor, 'loss_time_tensor_GConvGRU_v4b.pt')
print_runs_results(params, RUNS, results)
print(*results, sep='\n')
print(*time_list, sep='\n')