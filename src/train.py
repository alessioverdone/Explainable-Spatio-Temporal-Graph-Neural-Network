import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import mean_absolute_error
from src.utils import load_prediction_data


def _prepare_batch_train(batch, params, device):
    """
    Prende un batch (train/val/test) e restituisce i tensori già slice-ati
    come faceva training_step/validation_step/test_step.
    Ritorna anche x_power (solo usato per logging in val/test).
    """
    # x completo dal batch
    x_full = batch.x.to(device)
    y_full = batch.y.to(device)

    # slice di x come nel codice Lightning
    if params.multivariate:
        # x = batch.x[:, : int(LAGS * INPUT_CHANNELS)]
        x_input = x_full[:, : int(params.lags * params.input_channels)]
    else:
        # x = batch.x[:, : LAGS]
        x_input = x_full[:, : params.lags]

    # slice di y
    # y = batch.y[:, : PREDICTION_WINDOW]
    y_target = y_full[:, : params.prediction_window]

    # x_power = x[:, :LAGS] (serve solo per logging delle predizioni)
    x_power = x_input[:, : params.lags]

    edge_index = batch.edge_index.to(device)
    edge_weight = batch.edge_attr.to(device)

    return x_input, y_target, edge_index, edge_weight, x_power


def forward_step(model, criterion, batch, params, device):
    x_input, y_target, edge_index, edge_weight, x_power = _prepare_batch_train(batch, params, device)
    y_pred = model(x_input, edge_index, edge_weight)
    loss = criterion(y_pred, y_target)
    mae = mean_absolute_error(y_pred.detach().cpu().numpy(), y_target.detach().cpu().numpy())
    return loss, mae, x_power, y_pred, y_target


def train(params, data_module, model, device):
    train_loader, val_loader, test_loader = data_module.train_dataloader(), data_module.val_dataloader(), data_module.test_dataloader()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params.lr)
    current_lr = params.lr
    min_val_loss = float('inf')
    patience = -1  # parte da -1 come nel modulo
    val_loss_during_training = []

    # Per logging ordinato
    history = {
        "lr": [],
        "train_loss": [],
        "train_MAE": [],
        "val_loss": [],
        "val_MAE": [],
        "val_loss_during_training": val_loss_during_training,
        "test_loss": None,
        "test_MAE": None,
    }

    for epoch in range(params.epochs):
        # Limit train batches if needed
        train_min_length = min(params.limit_train_batches * params.len_train,
                               params.len_train)
        val_min_length = min(params.limit_val_batches * params.len_val,
                             params.len_val)

        # batch casuale da loggare in validazione (self.index)
        val_debug_batch_idx = np.random.randint(0, max(val_min_length - 1, 1))

        # log lr (in Lightning: self.log('lr', ... on_epoch=True))
        history["lr"].append(current_lr)

        # --------- TRAIN ---------
        model.train()
        running_train_loss = 0.0
        running_train_mae = 0.0
        n_train_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= train_min_length:
                break

            train_loss, batch_mae, _, _, _ = forward_step(model, criterion, batch, params, device)

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            running_train_loss += train_loss.item()
            running_train_mae += batch_mae
            n_train_batches += 1

        epoch_train_loss = running_train_loss / max(n_train_batches, 1)
        epoch_train_mae = running_train_mae / max(n_train_batches, 1)

        # --------- VALIDATION ---------
        if epoch % params.check_val_every_n_epoch == 0:
            model.eval()
            running_val_loss = 0.0
            running_val_mae = 0.0
            n_val_batches = 0

            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    if batch_idx >= val_min_length:
                        break

                    val_loss, batch_mae, x_power, y_pred, y_target = forward_step(model, criterion, batch, params, device)
                    running_val_loss += val_loss.item()
                    running_val_mae += batch_mae
                    n_val_batches += 1

                    if batch_idx == val_debug_batch_idx:
                        load_prediction_data(x_power, y_target, y_pred, params,"Validation")

            epoch_val_loss = running_val_loss / max(n_val_batches, 1)
            epoch_val_mae = running_val_mae / max(n_val_batches, 1)

            if epoch < 1:
                # nel Lightning: se current_epoch < 1 non applica la logica di LR scheduling
                pass
            else:
                if epoch_val_loss < min_val_loss:
                    min_val_loss = epoch_val_loss
                    patience = 0
                else:
                    patience += 1
                    if patience == params.lr_patience:
                        # Decadimento LR
                        current_lr = current_lr * params.decay_lr
                        for group in optimizer.param_groups:
                            group["lr"] = current_lr
                            print(group["lr"])
                        patience = 0

        # salva storico
        history["train_loss"].append(epoch_train_loss)
        history["train_MAE"].append(epoch_train_mae)
        history["val_loss"].append(epoch_val_loss)
        history["val_MAE"].append(epoch_val_mae)
        val_loss_during_training.append(epoch_val_loss)



        # Piccolo print stile logger Lightning
        print(f"[Epoch {epoch:03d}] "
            f"lr={current_lr:.6f} "
            f"train_loss={epoch_train_loss:.6f} "
            f"train_MAE={epoch_train_mae:.6f} "
            f"val_loss={epoch_val_loss:.6f} "
            f"val_MAE={epoch_val_mae:.6f} "
            f"patience={patience}")


    test_debug_indices = np.random.randint(0, max(val_min_length - 1, 1), 10)
    running_test_loss = 0.0
    running_test_mae = 0.0
    n_test_batches = 0

    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            test_loss, batch_mae, x_power, y_pred, y_target = forward_step(model, criterion, batch, params, device)
            running_test_loss += test_loss.item()
            running_test_mae += batch_mae
            n_test_batches += 1

            # logging predizioni (Lightning: if (batch_idx in self.index))
            if batch_idx in test_debug_indices:
                load_prediction_data(x_power, y_target, y_pred, params,"Test")

    final_test_loss = running_test_loss / max(n_test_batches, 1)
    final_test_mae = running_test_mae / max(n_test_batches, 1)

    history["test_loss"] = final_test_loss
    history["test_MAE"] = final_test_mae

    print(f"[TEST] loss={final_test_loss:.6f}  MAE={final_test_mae:.6f}")
    return model, history
