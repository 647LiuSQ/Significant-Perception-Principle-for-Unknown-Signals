import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams.update({'font.size': 5})
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
from main import generate_vandermonde_matrxi,generate_sample_point
import numpy as np

length_K = 10
det_vandermonde = np.ones((length_K))
for K in range(1,length_K):
    sample_interval = 0.125
    index = 0

    sample_number = 2 * K + 1

    sample_range = K * sample_interval

    sample_points = generate_sample_point(sample_number, sample_range * 2)

    vandermonde=generate_vandermonde_matrxi(sample_points)

    det_vandermonde[K]=np.linalg.det(vandermonde)

dpi=300
plt.figure(dpi=dpi)
plot_points = (np.array(range(length_K))*2+1)
plt.plot(plot_points,np.log(det_vandermonde),marker='o',label="det of Vandermonde")
plt.xlabel("Number of sample points")
plt.xticks(plot_points)
plt.gcf().subplots_adjust(left=0.10,top=0.90,bottom=0.18)
plt.ylabel('Log det(Vandermonde)')
plt.title("Determinant of Vandermonde matrix with respect to sample numbers")
# plt.savefig("determinant.pdf", format="pdf", transparent=True, dpi=dpi)

plt.show()