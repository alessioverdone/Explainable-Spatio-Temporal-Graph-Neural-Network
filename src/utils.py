from time import strftime
import torch
import random
import io
import PIL
from pylab import rcParams
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from palettable.cartocolors.sequential import SunsetDark_6



def getVariablesClass(inst):
    var = []
    cls = inst.__class__
    for v in cls.__dict__:
        if not callable(getattr(cls, v)):
            var.append(v)
    return var


def get_hyperparams_dict(p):
    params_list = getVariablesClass(p)
    d = dict()
    for pos, var in enumerate(params_list):
        d[var] = getattr(p, var)
    return d


def get_only_day_data(y, h, device):
    """
    Inputs:
        y : data to rpedict
    Outputs:
        night_mask : 1=day, 0=night
    """
    y.to(device)
    h.to(device)
    dim_y = y.shape
    ones = torch.ones(dim_y).to(device)
    zeros = torch.zeros(dim_y).to(device)
    mask = torch.where(y == 0.0, zeros, ones)
    h = mask * h

    return h


def buffer_plot_and_get(fig):
    """
    Util function for visualization output
    """
    buf = io.BytesIO()
    fig.savefig(buf)
    buf.seek(0)
    return PIL.Image.open(buf)


def plot_and_save_loss(loss, total_time, params):
    """
    Create images from features, preditions and targets data for data imputation task
    """

    params_img = {
        'axes.labelsize': 10,
        'font.family': 'Times New Roman',
        'font.size': 11,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'text.usetex': False,
        'figure.figsize': [4.7, 3.2],
        'lines.linewidth': 1.2
    }

    rcParams.update(params_img)
    matplotlib.rc('pdf', fonttype=42)
    # matplotlib.font_manager._rebuild()

    colors = SunsetDark_6.mpl_colors
    fig, ax = plt.subplots()
    ax.yaxis.grid(linewidth=0.5, alpha=0.3)

    x_axis = np.arange(0,len(loss)*5, 5)
    plt.plot(x_axis, torch.tensor(loss).cpu(), linestyle='-', color='b', label="Loss")  # Input sequence"
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    ax.legend()
    plt.tight_layout()
    id = random.randint(1, 1000000)
    #fig.savefig('imgs/' + str(id) + '_prova.pdf', bbox_inches='tight', pad_inches=0)
    plt.title("Validation loss during training")

    fig2, ax2 = plt.subplots()
    ax2.yaxis.grid(linewidth=0.5, alpha=0.3)
    time_per_epoch = total_time/params.epochs
    curr_step = 0
    x_axis_time = [0]
    for i in range(len(loss) -1 ):
        curr_step += 5*time_per_epoch
        x_axis_time.append(curr_step)
    x_axis_time = np.array(x_axis_time)
    plt.plot(x_axis_time, torch.tensor(loss).cpu(), linestyle='-', color='b', label="Loss")  # Input sequence"
    plt.xlabel('Time')
    plt.ylabel('MSE Loss')
    ax2.legend()
    plt.tight_layout()
    id = random.randint(1, 1000000)
    #fig2.savefig('imgs/' + str(id) + '_prova.pdf', bbox_inches='tight', pad_inches=0)
    plt.title("Validation loss during training")
    return x_axis_time


def load_prediction_data(x, y_f, h_f, params, phase):
    """
    Inputs:
        x : data batch corrupted
        h : predictions
        y : targets
    Outputs:
        Load images on wandb logger
    """

    index = random.randint(0, params.num_station - 1)
    features_f = x[index, :]
    predictions_f = h_f[index, :]
    targets_f = y_f[index, :]
    image_plot, plt_plot = visualization_output_imputation(features_f,
                                                           targets_f,
                                                           predictions_f,
                                                           params,
                                                           station_name=str(index))
    # wandb.log({phase + "_plot": plt_plot})
    #wandb.log({phase + "_images": wandb.Image(image_plot)})   uncomment when uncomment self.LOGGER in if in validation step



def visualization_output_imputation(x, y_f, h_f, params, station_name):
    """
    Create images from features, preditions and targets data for data imputation task
    """

    params_img = {
        'axes.labelsize': 10,
        'font.family': 'Times New Roman',
        'font.size': 11,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'text.usetex': False,
        'figure.figsize': [4.7, 3.2],
        'lines.linewidth': 1.2
    }

    rcParams.update(params_img)
    matplotlib.rc('pdf', fonttype=42)
    # matplotlib.font_manager._rebuild()

    x_axis_feature = np.arange(params.lags)
    x_axis_target = np.arange(params.lags - 1, params.lags + params.prediction_window)
    target_sequence = torch.cat((x[-1].unsqueeze(dim=0).cpu(), y_f.cpu()))
    predicted_sequence = torch.cat((x[-1].unsqueeze(dim=0).cpu(), h_f.cpu()))

    colors = SunsetDark_6.mpl_colors
    fig, ax = plt.subplots()
    ax.yaxis.grid(linewidth=0.5, alpha=0.3)

    plt.plot(x_axis_feature, x.cpu(), linestyle='-', color='b', label="S_x")  # Input sequence"
    plt.plot(x_axis_target, target_sequence.cpu(), linestyle='--', color="b", label="S_y")  # Target sequence
    plt.plot(x_axis_target, predicted_sequence.cpu(), linestyle='-', color="r", label="S_h")  # Predicted sequence
    plt.plot([x_axis_feature[-1], x_axis_feature[-1]], [-0.2, 1], linestyle='-.',
             color='k')  # , label="Current timestep")

    plt.xlabel('Hours')
    plt.ylabel('Normalized power')
    ax.legend()
    plt.tight_layout()
    id = random.randint(1, 1000000)
    if params.save_imgs:
        fig.savefig('imgs/' + str(id) +'_Notte_'+ str(params.notte)+str('Win_')+str(params.prediction_window)+'_prova.pdf', bbox_inches='tight', pad_inches=0)

    plt.title(station_name)
    pil_image = buffer_plot_and_get(fig)

    return pil_image, plt


# Cumulative loss display
def loss_used(params):
    loss_list = []
    if params.forecasting:
        if params.multivariate:
            loss_list.append('test_loss_FM_power')
            loss_list.append('test_MAE_FM')
        else:
            loss_list.append('test_loss_FU')
            loss_list.append('test_MAE_FU')

    return loss_list


def get_value_of_same_loss(list_of_dict, name):
    values = []
    for d in list_of_dict:
        values.append(d[name])
    return np.array(values)


def print_runs_results(params, runs, results):
    loss_names = loss_used(params)
    for name in loss_names:
        loss_values = get_value_of_same_loss(results, name)
        mean = loss_values.mean()
        std = loss_values.std()
        print("----", name, "----")
        print("Mean: ", mean, "Std: ", std)
        print("EXC_Mean: ", str(mean).replace('.', ','), "EXC_Std: ", str(std).replace('.', ','), '\n')


# Define run name
def get_run_name(db, input_ws, output_ws, params):
    # Test
    test = '-'
    if params.forecasting:
        test = 'F'
        if params.multivariate:
            test += 'M'

    name_run = "%s_%s_%s_%s_%s" % (params.gnn_model, test, db, input_ws, output_ws)
    return name_run

def update_params(data_module, params):
    params.num_station = data_module.num_station
    params.len_train, params.len_val, params.len_test = data_module.get_len_loader()
    print(params.len_train, params.len_val, params.len_test)
    print('Number of station: ', str(params.num_station))
    params.name_run = params.exp_name + '__' + strftime("%d/%m/%y") + '_' + strftime("%H:%M:%S")
    print("Run name: ", params.name_run)
    return params