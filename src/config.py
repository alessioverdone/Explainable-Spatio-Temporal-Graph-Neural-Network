import time

import torch
from time import strftime

class Hyperparameters():
    name_project = 'prova'
    name_run = 'run_' + strftime("%d/%m/%y") + '_' + strftime("%H:%M:%S")

    # training parameters
    batch_size = 16  # da 28 a 39 non funziona se reproducibile=False
    epochs = 100
    lr = 1e-3  # 1e-4
    decay_lr = 0.9
    lr_patience = 3
    lags = 24
    prediction_window = 24
    num_station = 0
    len_train = 0
    len_val = 0
    len_test = 0
    num_layers = 9
    input_channels = 5

    # model parameters
    gnn_model = "gnn_cnn"
    node_features = lags  # lags  # 32
    filter_size = 2  # 3 top

    # mlp parameters
    output_dim = prediction_window

    # use case
    forecasting = True
    multivariate = True

    # training
    save_imgs = False
    debug = False
    seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"

    num_workers = 2  # multiprocessing.cpu_count()
    fast_dev_run = False
    logger = False
    train_valtest_ratio = 0.7
    bar_refresh_rate = 1
    gradient_clip = 0
    accumulate_gradient_batches = 1
    limit_train_batches = 1.0  # 1.0 # 1500
    limit_val_batches = 1.0  # 1.0 # 400
    limit_test_batches = 1.0
    init_limit_ts = 0
    end_limit_ts = -1  # 8640 # 2160
    only_day_values = False
    auto_lr_find = False
    check_val_every_n_epoch = 5

    # dataset
    path_dataset = r'..\data\pv31\generated_time_series_output_31_with_weigth_multivariate_and_time.json'

    # other
    notes = ""
    notte = False

    # window
    in_ws = 24
    lags = in_ws
    out_win = 24
    prediction_window = out_win
    output_mlp_dimension_forecasting = out_win
    ts_selection_step = 4

    # lstm
    lstm_hidden_dimension = 50
    lstm_layers = 6

    # dataset
    db = 'pv31t'
    runs = 1
    reproducible = True
    exp_name = 'run_0'  # get_run_name(db, in_ws, out_win, params)

    start_time = time.time()
