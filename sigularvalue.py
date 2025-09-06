import math
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams.update({'font.size': 12})
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

from our_methods_vs_finite_difference import generate_vandermonde_matrxi,generate_sample_point
import numpy as np
def proportion_of_energy(sigma):
    accumulate_energy=np.zeros(len(sigma)+1)
    total_energay = np.sum(sigma)
    for i in range(1,len(sigma)+1):
        accumulate_energy[i]=accumulate_energy[i-1]+sigma[i-1]/total_energay
    return accumulate_energy



length_K = 20
det_vandermonde = np.ones((length_K))
dpi = 300
plt.figure(dpi=300)
for K in range(4,length_K,2):
    sample_interval = 0.125
    index = 0


    sample_number = 2 * K + 1

    # sample_range = K * sample_interval
    sample_range = 0.5
    sample_points = generate_sample_point(sample_number, sample_range * 2)

    vandermonde=generate_vandermonde_matrxi(sample_points)
    factorial=np.diag([1/math.factorial(i) for i in range(sample_number)] )
    U,sigma,V=np.linalg.svd(vandermonde.dot(factorial))


    # print(sigma)
    # print(np.array(range(sample_number+1))/sample_number)
    proportion_index=np.array(range(sample_number + 1)) / sample_number
    accumulate_energy = proportion_of_energy(sigma)
    plt.plot(proportion_index,accumulate_energy, label="{0} sample points".format(sample_number), marker='.',linestyle='--')

plt.legend(loc="lower right", fontsize=6)
plt.title("Singular value analysis of measurement matrices", fontsize=7)
plt.xlabel("Proportion of number", fontsize=6.5)
plt.ylabel("Proportion of energy", fontsize=6.5)
plt.xticks( fontsize=6)
plt.yticks(fontsize=6)
plt.show()
# plt.savefig("Singular value analysis of measurement matrices.pdf", format="pdf",
#              transparent=True, dpi=dpi)


