import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MultipleLocator

x1 = np.array([1.0, 3778117, 37478755, 150184342, 300788029, 601010669])
y1 = np.array([1.0, 0.9825611406409129, 0.9658393671786716, 0.947672261052749, 0.9337630268279412, 0.9183861381994727])
#x2 = np.array([1.0, 3778117, 37478755, 150184342, 300788029, 601010669])
#y2 = np.array([1.0, 0.9826197352083595, 0.9658840106586308, 0.9476890023577337, 0.9337686072629361, 0.9183917186344676])

x3 = np.array([0, 3356675, 33596809, 133951027, 268177316, 537020923])
y3 = np.array([0, 0.1499752982020378, 0.29901477644443514, 0.36907796862125397, 0.3925772254705429, 0.41237927882671355])

l1, = plt.plot(x1, y1, color='red', label='training-set GIAANN.\ntrain c seg=4, f seg=4. inference seed=8.')	#direct connectivity enforced
#l2, = plt.plot(x2, y2, color='darkred', label='training-set GIAANN direct connectivity relaxed.\ntrain c seg=4, f seg=4. inference seed=8.')
l3, = plt.plot(x3, y3, color='magenta', label='training-set RoBERTa.\n6-layers, 512-token context window.')

ax = plt.gca()
ax.xaxis.set_major_locator(MultipleLocator(100_000_000))
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1_000_000:g}M"))
ax.xaxis.set_minor_locator(AutoMinorLocator(5))  # Four minor ticks per 10M interval
plt.yticks(np.arange(0, 1.0+0.1, 0.1))
ax.yaxis.set_minor_locator(MultipleLocator(0.01))

plt.xlabel("number of GIAANN o200k_base or RoBERTa byte-level BPE tokens")
plt.ylabel("OSCAR-2201 training-set accuracy (Top-1)")
plt.title("GIAANN Proto 2t with subword tokeniser")

plt.legend(handles=[l1, l3], loc='center right', bbox_to_anchor=(1.0, 0.65))

plt.savefig("protov2t-oscar-train-top1-accuracy-models-inferenceLeakyIntegrateAndFire-predictionConstraints.pdf", format="pdf", bbox_inches="tight")
plt.show()
