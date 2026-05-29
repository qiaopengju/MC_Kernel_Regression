import matplotlib.pyplot as plt
import numpy as np

def draw(spp:list, loss:list, label:list, style:list, title=""):
    y_max = np.max(np.concatenate(loss))
    y_min = np.min(np.concatenate(loss))
    plt.xlim(np.min(spp)-5, np.max(spp)+200)
    plt.ylim(y_min-5e-4, y_max+3e-3)

    plt.figure(figsize=(4,6))
    plt.xlabel("spp")
    plt.title(title)
    plt.ylabel("loss")
    plt.yscale("log")
    plt.xscale("log")
    # plt.grid(True, which="both", linestyle="--")
    # plt.yticks([1e-1, 1e-2, 1e-3, 1e-4, eps], ["${10^{-1}}$", "${10^{-2}}$", "${10^{-3}}$", "${10^{-4}}$", "0",])
    plt.yticks([1e-1, 1e-2], ["${10^{-1}}$", "${10^{-2}}$"])
    # plt.yticks([1e-2], ["${10^{-2}}$"])
    # plt.yticks([1e-1], ["${10^{-1}}$"])

    for i, l in enumerate(loss):
        plt.plot(spp, l, f'{style[i]}', label=label[i])

SPP = [ 32 ,64 ,128, 256 ,512 ,1024 ,2048]

rMSE_PT = [ 
            0.050648045,
            0.035638765,
            0.025111184,
            0.017587066,
            0.01223579,
            0.008363798,
            0.005465787,

            # 0.183909595,
            # 0.130250826,
            # 0.092056304,
            # 0.065224037,
            # 0.046243999,
            # 0.032748148,
            # 0.023336334,
        ]
rMSE_spatial = [
            0.01747716,
            0.015058603,
            0.013533045,
            0.012108183,
            0.011040344,
            0.01014397,
            0.009353954,

            # 0.117110431,
            # 0.096718818,
            # 0.079011485,
            # 0.06607382,
            # 0.056072116,
            # 0.048118632,
            # 0.041738767,

        ]
rMSE_shrink = [
            0.016628163,
            0.013952986,
            0.011821021,
            0.009912144,
            0.008220236,
            0.006606902,
            0.004986855,

            # 0.105591677,
            # 0.0846055,
            # 0.063272819,
            # 0.04663302,
            # 0.034028791,
            # 0.025084723,
            # 0.018709157,
        ]

draw(SPP, loss=[rMSE_PT, rMSE_spatial, rMSE_shrink], label=["PT", "wo shrink", "shrink"], style=["s-", "^--", "o-."], title="rMSE Loss")
# draw(SPP, loss=[rMSE_PT, rMSE_spatial], label=["PT", "spatial denoiser", "shrink denoiser"], style=["-", "--", "-."], eps=eps, title="rMSE Loss")
plt.legend()
plt.show()
# plt.savefig('dragon.png')
plt.savefig('curly.png')