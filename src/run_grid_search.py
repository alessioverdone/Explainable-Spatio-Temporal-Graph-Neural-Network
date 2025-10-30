from src.config import HyperParameters
from train import *
import time
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import WandbLogger
from time import strftime
from pytorch_lightning.callbacks.early_stopping import EarlyStopping


params = HyperParameters()
results = []

if params.DEBUG:
    params.EPOCHS = 6
    params.LIMIT_TRAIN_BATCHES = 5
    params.LIMIT_VAL_BATCHES = 5
    params.LIMIT_TEST_BATCHES = 5
    params.LOGGER = False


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