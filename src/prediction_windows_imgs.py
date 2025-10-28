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