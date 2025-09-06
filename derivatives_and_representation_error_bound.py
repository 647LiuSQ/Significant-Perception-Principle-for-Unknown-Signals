import math
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams.update({'font.size': 4})
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

j=0
def function(n):
    return (0.0625/2**j)**n*((n)/2)**(n+1)*((n)/2+1)**n / math.factorial(n) +  1/ math.factorial(n+1)

listt=[i for i in range(3,20)]

value=[function(np.array(i).astype(int)) for i in range(3,20)]

dpi=300
plt.figure(dpi=dpi)
plt.plot(listt, value, marker='o',color=(0,1,0))
plt.title("The relationship between function representation's error bound and number of sample points")
plt.gcf().subplots_adjust(left=0.10, top=0.90, bottom=0.18)
plt.xlabel("Number of sample points")
plt.ylabel("Error bound")
# plt.savefig("The relationship between fre bound and nsp.pdf", format="pdf",
#             transparent=True, dpi=dpi)

plt.show()

dpi = 300


for k in range(1,8):
    def function(n):
        return ((0.0625)**(n+1-k))*((n)/2)**(2*n+1-k) / math.factorial(n-k)

    listt=[i for i in range(max(k+1,3),15)]

    value=[function(np.array(i).astype(int)) for i in range(max(k+1,3),15)]
    plt.figure(dpi=dpi)
    plt.plot(listt,value,marker='o')
    if k == 1:

        plt.title(f"The relationship between {k}st derivative's error bound and number of sample points",loc="left")
        plt.xlabel("Number of sample points")

        plt.ylabel("Error bound")
    elif k == 2:
        plt.title(f"The relationship between {k}nd derivative's error bound and number of sample points",loc="left")
        plt.xlabel("Number of sample points")

        plt.ylabel("Error bound")
    elif k == 3:
        plt.title(f"The relationship between {k}nd derivative's error bound and number of sample points",loc="left")
        plt.xlabel("Number of sample points")

        plt.ylabel("Error bound")
    else:
        plt.title(f"The relationship between {k}nd derivative's error bound and number of sample points",loc="left")



        plt.xlabel("Number of sample points")

        plt.ylabel("Error bound")
    #plt.savefig(f"The relationship between {k}th derivative's error bound and number of sample points.pdf",
    #            format="pdf",
    #            transparent=True, dpi=dpi)
    plt.show()