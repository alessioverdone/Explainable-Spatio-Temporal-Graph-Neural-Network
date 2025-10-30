import torch
import random
from pylab import rcParams
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from palettable.cartocolors.sequential import SunsetDark_6


def plot_time_plot_for_validation_results():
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

    gnncnn = torch.load("loss_time_tensor_GNNCNN_v4.pt")
    gconvlstm = torch.load("loss_time_tensor_GCONVLSTM_v4b.pt")
    gconvgru = torch.load("loss_time_tensor_GCONVGRU_v4.pt")
    gclstm = torch.load("loss_time_tensor_GCLSTM_v4.pt")
    dcrnn = torch.load("loss_time_tensor_DCRNN_v4.pt")
    lstm = torch.load("loss_time_tensor_LSTM_v4b.pt")

    models = [gnncnn, gconvlstm, gconvgru, gclstm, dcrnn, lstm]
    models_name = ["GCN1D", "GConvLSTM", "GConvGRU", "GCLSTM", "DCRNN", "LSTM"]

    loss_threshold_0 = 0.025
    list_treshold_time_0 = []
    for i in range(len(models)):
        actual_model = models[i]
        actual_model_name = models_name[i]
        for j in range(1, actual_model.shape[1]):
            loss_val = actual_model[0, j]
            if loss_val < loss_threshold_0:
                threshold_time = round(float(actual_model[1, j]), 2)
                list_treshold_time_0.append(threshold_time)
                # print(models_name[i])
                break
            else:
                continue

    print(list_treshold_time_0)

    loss_threshold_1 = 0.015
    list_treshold_time_1 = []
    for i in range(len(models)):
        actual_model = models[i]
        actual_model_name = models_name[i]
        for j in range(1, actual_model.shape[1]):
            loss_val = actual_model[0, j]
            if loss_val < loss_threshold_1:
                threshold_time = round(float(actual_model[1, j]), 2)
                list_treshold_time_1.append(threshold_time)
                # print(models_name[i])
                break
            else:
                continue

    print(list_treshold_time_1)
    loss_threshold_2 = 0.01
    list_treshold_time_2 = []
    for i in range(len(models)):
        actual_model = models[i]
        actual_model_name = models_name[i]
        flag_reached = False
        for j in range(1, actual_model.shape[1]):
            loss_val = actual_model[0, j]
            if loss_val < loss_threshold_2:
                threshold_time = round(float(actual_model[1, j]), 2)
                list_treshold_time_2.append(threshold_time)
                flag_reached = True
                break
            else:
                continue
        if flag_reached == False:
            list_treshold_time_2.append(0)

    print(list_treshold_time_2)

    loss_threshold_3 = 0.005
    list_treshold_time_3 = []
    for i in range(len(models)):
        actual_model = models[i]
        actual_model_name = models_name[i]
        flag_reached = False
        for j in range(1, actual_model.shape[1]):
            loss_val = actual_model[0, j]
            if loss_val < loss_threshold_3:
                threshold_time = round(float(actual_model[1, j]), 2)
                list_treshold_time_3.append(threshold_time)
                flag_reached = True
                break
            else:
                continue
        if flag_reached == False:
            list_treshold_time_3.append(0)

    print(list_treshold_time_3)

    loss_threshold_4 = 0.002
    list_treshold_time_4 = []
    for i in range(len(models)):
        actual_model = models[i]
        actual_model_name = models_name[i]
        flag_reached = False
        for j in range(1, actual_model.shape[1]):
            loss_val = actual_model[0, j]
            if loss_val < loss_threshold_4:
                threshold_time = round(float(actual_model[1, j]), 2)
                list_treshold_time_4.append(threshold_time)
                flag_reached = True
                break
            else:
                continue
        if flag_reached == False:
            list_treshold_time_4.append(0)

    print(list_treshold_time_4)

    labels = [str(loss_threshold_0), str(loss_threshold_1), str(loss_threshold_2), str(loss_threshold_3),
              str(loss_threshold_4)]
    mod1 = [list_treshold_time_0[0], list_treshold_time_1[0], list_treshold_time_2[0], list_treshold_time_3[0],
            list_treshold_time_4[0]]
    mod2 = [list_treshold_time_0[1], list_treshold_time_1[1], list_treshold_time_2[1], list_treshold_time_3[1],
            list_treshold_time_4[1]]
    mod3 = [list_treshold_time_0[2], list_treshold_time_1[2], list_treshold_time_2[2], list_treshold_time_3[2],
            list_treshold_time_4[2]]
    mod4 = [list_treshold_time_0[3], list_treshold_time_1[3], list_treshold_time_2[3], list_treshold_time_3[3],
            list_treshold_time_4[3]]
    mod5 = [list_treshold_time_0[4], list_treshold_time_1[4], list_treshold_time_2[4], list_treshold_time_3[4],
            list_treshold_time_4[4]]
    mod6 = [list_treshold_time_0[5], list_treshold_time_1[5], list_treshold_time_2[5], list_treshold_time_3[5],
            list_treshold_time_4[5]]
    mod_list = [mod1, mod2, mod3, mod4, mod5, mod6]

    x = np.arange(len(labels))  # the label locations
    width = 0.15  # the width of the bars

    # rects1 = ax.bar(x - width*5.5 / 2, mod1, width, label=models_name[0])
    # rects2 = ax.bar(x - width*3.5 / 2, mod2, width, label=models_name[1])
    # rects3 = ax.bar(x - width*1.5 / 2, mod3, width, label=models_name[2])
    # rects4 = ax.bar(x + width*1.5 / 2, mod4, width, label=models_name[3])
    # rects5 = ax.bar(x + width*3.5 / 2, mod5, width, label=models_name[4])
    # rects6 = ax.bar(x + width*5.5 / 2, mod6, width, label=models_name[5])

    rects1 = ax.bar(x - width * 2.5, mod1, width, label=models_name[0], color='b')
    rects2 = ax.bar(x - width * 1.5, mod2, width, label=models_name[1], color='g')
    rects3 = ax.bar(x - width * 0.5, mod3, width, label=models_name[2], color='r')
    rects4 = ax.bar(x + width * 0.5, mod4, width, label=models_name[3], color='c')
    rects5 = ax.bar(x + width * 1.5, mod5, width, label=models_name[4], color='m')
    rects6 = ax.bar(x + width * 2.5, mod6, width, label=models_name[5], color='y')
    rects_list = [rects1, rects2, rects3, rects4, rects5, rects6]

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Time (m) ')
    ax.set_xlabel('MSE')
    # ax.set_title('Time needed to reach MSE step values')
    ax.set_xticks(x, labels)
    ax.legend()

    # ax.bar_label(rects1, padding=3)
    # ax.bar_label(rects2, padding=3)
    # ax.bar_label(rects3, padding=3)
    # ax.bar_label(rects4, padding=3)
    # ax.bar_label(rects5, padding=3)
    # ax.bar_label(rects6, padding=3)

    fig.tight_layout()
    """for i in range(len(rects_list)):
        rect = rects_list[i]
        mod = mod_list[i]
        for j in range(len(rect)):
            bar = rect[j]
            elem= mod[j]
            if elem == 0:
                elem = ''
            plt.annotate(elem, xy=(bar.get_width()/2 + bar.get_x() , bar.get_y() + bar.get_height() ), ha='center', va='bottom')"""
    id = random.randint(1, 1000000)
    fig.savefig('imgs/' + str(id) + '_prova_istogramma5.pdf', bbox_inches='tight', pad_inches=0)

    # plt.show()


def plot_validation_results():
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
    ax.set_yscale('log')

    gnncnn = torch.load("loss_time_tensor_GNNCNN_v4.pt")
    gconvlstm = torch.load("loss_time_tensor_GCONVLSTM_v4.pt")
    gconvgru = torch.load("loss_time_tensor_GCONVGRU_v4.pt")
    gclstm = torch.load("loss_time_tensor_GCLSTM_v4.pt")
    dcrnn = torch.load("loss_time_tensor_DCRNN_v4.pt")
    lstm = torch.load("loss_time_tensor_LSTM_v4b.pt")

    plt.plot(gnncnn[1], gnncnn[0], linestyle='-', color='b', label="GCN1D")
    plt.plot(gconvlstm[1], gconvlstm[0], linestyle='-', color='g', label="GConvLSTM")
    plt.plot(gconvgru[1], gconvgru[0], linestyle='-', color='r', label="GConvGRU")
    plt.plot(gclstm[1], gclstm[0], linestyle='-', color='c', label="GCLSTM")
    plt.plot(dcrnn[1], dcrnn[0], linestyle='-', color='m', label="DCRNN")
    plt.plot(lstm[1][1:], lstm[0][1:], linestyle='-', color='y', label="LSTM")

    plt.xlabel('Time (m)')
    plt.ylabel('MSE')
    ax.legend()
    plt.tight_layout()
    id = random.randint(1, 1000000)
    fig.savefig('imgs/' + str(id) + '_prova_val_res_v5_log.pdf', bbox_inches='tight', pad_inches=0)
    # plt.title("Comparation of validation loss during training")

    fig, ax = plt.subplots()
    factor = 5
    x_axis_gnncnn = np.arange(0, gnncnn.shape[1] * factor, factor)
    x_axis_gconvlstm = np.arange(0, gconvlstm.shape[1] * factor, factor)
    x_axis_gconvgru = np.arange(0, gconvgru.shape[1] * factor, factor)
    x_axis_gclstm = np.arange(0, gclstm.shape[1] * factor, factor)
    x_axis_dcrnn = np.arange(0, dcrnn.shape[1] * factor, factor)
    x_axis_lstm = np.arange(0, lstm.shape[1] * factor, factor)
    plt.plot(x_axis_gnncnn, gnncnn[0], linestyle='-', color='b', label="GnnCnn1D")
    plt.plot(x_axis_gconvlstm, gconvlstm[0], linestyle='-', color='g', label="GConvLSTM")
    plt.plot(x_axis_gconvgru, gconvgru[0], linestyle='-', color='r', label="GConvGRU")
    plt.plot(x_axis_gclstm, gclstm[0], linestyle='-', color='c', label="GCLSTM")
    plt.plot(x_axis_dcrnn, dcrnn[0], linestyle='-', color='m', label="DCRNN")
    plt.plot(x_axis_lstm, lstm[0], linestyle='-', color='y', label="LSTM")

    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    ax.legend()
    plt.tight_layout()
    id = random.randint(1, 1000000)
    # fig.savefig('imgs/' + str(id) + '_prova.pdf', bbox_inches='tight', pad_inches=0)
    # plt.title("Comparation of validation loss during training")
    plt.show()


# plot_time_plot_for_validation_results()


plot_validation_results()


def visualization_output_(mse, mae):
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

    x = np.arange(24)

    # l1 = ax.plot(mean_mse, label="MSE")
    # ax.fill_between(x, mean_mse-std_mse, mean_mse+std_mse, alpha=0.5)
    l2 = ax.plot(mean_mae, label="MAE", color='#CC4F1B')
    ax.fill_between(x, mean_mae - std_mae, mean_mae + std_mae, alpha=0.5, edgecolor='#CC4F1B', facecolor='#FF9848')
    plt.xlabel("Hours")
    plt.ylabel("Error")
    plt.title("Prediction errors over different prediction windows sizes")
    ax.legend()
    plt.tight_layout()
    plt.show()
    id = "pred_win_mae_6lay"
    # fig.savefig('H:\Il mio Drive\PhD ICT\Code\Fase_2\Projects\\test_architettura_2\\test_16\\imgs/' + str(id) + '_prova.pdf', bbox_inches='tight', pad_inches=0)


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

    x_axis = np.arange(0, len(loss) * 5, 5)
    plt.plot(x_axis, torch.tensor(loss).cpu(), linestyle='-', color='b', label="Loss")  # Input sequence"
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    ax.legend()
    plt.tight_layout()
    id = random.randint(1, 1000000)
    # fig.savefig('imgs/' + str(id) + '_prova.pdf', bbox_inches='tight', pad_inches=0)
    plt.title("Validation loss during training")

    fig2, ax2 = plt.subplots()
    ax2.yaxis.grid(linewidth=0.5, alpha=0.3)
    time_per_epoch = total_time / params.EPOCHS
    curr_step = 0
    x_axis_time = [0]
    for i in range(len(loss) - 1):
        curr_step += 5 * time_per_epoch
        x_axis_time.append(curr_step)
    x_axis_time = np.array(x_axis_time)
    plt.plot(x_axis_time, torch.tensor(loss).cpu(), linestyle='-', color='b', label="Loss")  # Input sequence"
    plt.xlabel('Time')
    plt.ylabel('MSE Loss')
    ax2.legend()
    plt.tight_layout()
    id = random.randint(1, 1000000)
    # fig2.savefig('imgs/' + str(id) + '_prova.pdf', bbox_inches='tight', pad_inches=0)
    plt.title("Validation loss during training")
    return x_axis_time



import numpy as np
import matplotlib.pyplot as plt
from pylab import rcParams
import matplotlib
from palettable.cartocolors.sequential import SunsetDark_6


f = open("H:\Il mio Drive\PhD ICT\Code\Fase_2\Projects\\test_architettura_2\\test_16\\all_results.txt", "r")
list_results=[]
for line in f:
    l = line.strip().split("\t")
    if len(l) < 5:
        continue
    else:
        list_results.append(l[-3:-1])
    print(l)
for elem in list_results:
    print(elem)
id=0
test=-1
matrix_mse = np.zeros((24,3))
matrix_mae = np.zeros((24,3))
print(matrix_mse.shape)
for elem in list_results:
    if elem[0] == 'MAE':
        id = 0
        test +=1
        continue
    matrix_mse[id][test] = float(elem[0])
    matrix_mae[id][test] = float(elem[1])
    id += 1
print(matrix_mse)
print(matrix_mae)

mean_mse = np.mean(matrix_mse, axis=-1)
std_mse = np.std(matrix_mse, axis=-1)
mean_mae = np.mean(matrix_mae, axis=-1)
std_mae = np.std(matrix_mae, axis=-1)


#fig, ax = plt.subplots()

#l1 = ax.plot(mean_mse, label="MSE")
#l2 = ax.plot(mean_mae, label="MAE")

#plt.xlabel("Hours")
#plt.ylabel("Error")
#plt.title("Prediction errors over different prediction windows sizes")
#ax.legend()
#plt.show()
#print(*mean_mse, sep = "\n")
#print(std_mse)
#print(mean_mae)
#print(std_mae)

for elem in mean_mse : print("{0:0.6f}".format(elem))
print("***")
for elem in std_mse : print("{0:0.6f}".format(elem))
print("***")
for elem in mean_mae : print("{0:0.6f}".format(elem))
print("***")
for elem in std_mae : print("{0:0.6f}".format(elem))


def visualization_output_(mse, mae):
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

    x = np.arange(24)

    l1 = ax.plot(mean_mse, label="MSE")
    ax.fill_between(x, mean_mse-std_mse, mean_mse+std_mse, alpha=0.5)
    l2 = ax.plot(mean_mae, label="MAE", color = '#CC4F1B')
    ax.fill_between(x, mean_mae-std_mae, mean_mae+std_mae, alpha=0.5, edgecolor='#CC4F1B', facecolor='#FF9848')
    plt.xlabel("Hours")
    plt.ylabel("Error")
    plt.title("Prediction errors over different prediction windows sizes")
    ax.legend()
    plt.tight_layout()
    plt.show()
    id="pred_win_mae_6lay"
    fig.savefig('H:\Il mio Drive\PhD ICT\Code\Fase_2\Projects\\test_architettura_2\\test_16\\imgs/' + str(id) + '_prova2.pdf', bbox_inches='tight', pad_inches=0)

visualization_output_(mean_mse, mean_mae)