import numpy as np
from scipy.special import lambertw

for epsilon in [1,0.1,0.01,0.001,0.0001,0.00001]:
    c=1/2
    b = np.log(4/np.e)
    d = -np.log(epsilon) + np.log(13*np.e**2/24/np.sqrt(2*np.pi))

    print("epsilon",epsilon,"N0",int(np.ceil((c/b*lambertw(b/c * np.exp(d/c))).real)))