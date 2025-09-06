import numpy as np
import math
import matplotlib.pyplot as plt
import itertools
import matplotlib
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams.update({'font.size': 5})
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42



def fitting_function(x,a_array):
    truncated_number = len(a_array)
    summation = np.zeros(len(x))
    for i in range(truncated_number):
        summation+= a_array[i]*x**(i)
    return summation


# def sample_function(x):
#     return np.sin(x)


def sample_function(x):
    return np.sin(x)*np.sin(10*x)

# def sample_function(x):
#     a = 2
#     return np.sin(a*x)

# def sample_function(x):
#     a = 2
#     return np.exp(a*x)

# def function_derivative(sample_number):
#     a = 1
#
#     derivative = np.zeros(sample_number)
#     for i in range(sample_number):
#         derivative[i] =np.sin(i*np.pi/2)
#     return derivative


def function_derivative(sample_number):
    a = 9
    b= 11
    derivative = np.zeros(sample_number)
    for i in range(sample_number):
        derivative[i] =( a**i*np.cos(i*np.pi/2) - b**i*np.cos(i*np.pi/2))/2
    return derivative
# def function_derivative(sample_number):
#     a = 2
#     derivative = np.zeros(sample_number)
#     for i in range(sample_number):
#         derivative[i] = a**i*np.sin(i*np.pi/2)
#     return derivative
#
# def function_derivative(sample_number):
#     a = 2
#     derivative = np.zeros(sample_number)
#     for i in range(sample_number):
#         derivative[i] = a**i
#     return derivative
#sample nubmer should be odd


def generate_sample_point(sample_number,sample_range):
    sample_interval = sample_range/(sample_number-1)
    sample_points = np.array([i for i in range(sample_number)])-sample_number//2
    sample_points = sample_points*sample_interval
    # print(sample_points)
    return sample_points


def generate_vandermonde_matrxi(sample_points):
    sample_number = len(sample_points)
    vandermonde_matrix = np.ones((sample_number,sample_number),np.float64)
    for i in range(sample_number):
        for j in range(1,sample_number):
            vandermonde_matrix[i,j] = sample_points[i]**j
    return vandermonde_matrix


def generate_inverse_vandermonde_matrix(sample_points):
    sample_number = len(sample_points)
    inverse_vandermonde_matrix = np.ones((sample_number, sample_number), np.float64)
    for i in range(sample_number):
        for j in range(sample_number):
            data = [l for l in range(sample_number) if l!=j]
            combs = np.array(list(itertools.combinations(data, sample_number-1-i)))
            # print(combs)
            summation = 0
            for l in range(len(combs)):
                product =1
                for m in range(len(combs[0])):
                    if m!=j:
                        product*=sample_points[combs[l,m]]/(sample_points[j]-sample_points[m])
                    if m==j:
                        product*=sample_points[combs[l,m]]
                for m in range(len(combs[0]),sample_number):
                    if m!=j:
                        product = product/(sample_points[j]-sample_points[m])
                summation+=product
            inverse_vandermonde_matrix[i,j] = (-1)**(sample_number - 1 - i)*summation
    return  inverse_vandermonde_matrix


def calculate_derivative(vandermonde,function_value):
    sample_number = len(function_value)
    an_ours = np.linalg.inv(vandermonde).dot(function_value).reshape(-1)
    derivative_ours = np.zeros_like(an_ours)
    for i in range(sample_number):
        derivative_ours[i] = an_ours[i]*math.factorial(i)
    return derivative_ours


def calculate_derivative_from_an(an_ours):
    sample_number=len(an_ours)
    derivative_ours = np.zeros_like(an_ours)
    for i in range(sample_number):
        derivative_ours[i] = an_ours[i]*math.factorial(i)
    return derivative_ours


def calculate_an_coefficient(vandermonde,function_value):
    an_ours = np.linalg.inv(vandermonde).dot(function_value).reshape(-1)
    return an_ours


def calculate_an_coefficient_through_sample_points(sample_points,function_value):
    vandermonde=generate_vandermonde_matrxi(sample_points)
    an_ours= calculate_an_coefficient(vandermonde,function_value)
    return an_ours


def calculate_derivative_through_sample_points(sample_points,function_value):
    vandermonde=generate_vandermonde_matrxi(sample_points)
    derivative_ours = calculate_derivative(vandermonde,function_value)
    return derivative_ours


def finite_difference(sample_interval,sample_function,sample_order):
    finite_difference_value = 0
    for i in range(sample_order+1):
        finite_difference_value+=(-1)**(sample_order-i) *(
                math.factorial(sample_order)/math.factorial(sample_order-i)/math.factorial(i))*sample_function(i*sample_interval)
    return finite_difference_value/sample_interval**sample_order


def calculating_the_vandermonde_inverse_through_sample_points(sample_points,function_value):
    new_a = function_value.copy()
    n = len(sample_points)-1 #x0,...,xn
    for k in range(n):
        for i in range(n,k,-1):
            new_a[i] = (new_a[i]-new_a[i-1])/(sample_points[i]-sample_points[i-k-1])
    for k in range(n-1,-1,-1):
        for i in range(k,n):
            new_a[i]=new_a[i]-new_a[i+1]*sample_points[k]
    return new_a

if __name__ == '__main__':


    K =5
    sample_interval = 0.5
    index = 0
    # sample_interval_list = [0.5,0.25,0.125,0.0625,0.03125,0.015625,0.0078125]#,0.00178,0.00089,0.00044,0.00022]
    sample_interval_list = [0.5,0.25,0.125,0.0675,0.03375]#,0.00178,0.00089,0.00044,0.00022]

    # sample_interval_list = [0.0178,0.00178,0.00089,0.00044,0.00022]

    sample_number = 2 * K + 1
    error_matrix = np.zeros((len(sample_interval_list), sample_number))
    error_matrix_finite = np.zeros((len(sample_interval_list), sample_number))
    for sample_interval in sample_interval_list:
        sample_range = K*sample_interval

        sample_points=generate_sample_point(sample_number, sample_range*2)
        function_value = sample_function(sample_points).reshape(-1,1)
        vandermonde=generate_vandermonde_matrxi(sample_points)
        inverse_vandermonde_matrix= generate_inverse_vandermonde_matrix(sample_points)



        # an = calculate_an_coefficient(vandermonde, function_value)
        # an=calculating_the_vandermonde_inverse_through_sample_points(sample_points, function_value).reshape(-1)


        derivative_ours = calculate_derivative(vandermonde,function_value)
        # derivative_ours = calculate_derivative_from_an(an)

        derivative_oracle = function_derivative(sample_number)
        # print(derivative_oracle)
        derivative_finite_difference = np.array([finite_difference(sample_interval,sample_function,sample_order) for sample_order in range(sample_number)])
        # print(derivative_finite_difference)
        error_ours = np.abs(derivative_oracle-derivative_ours)
        error_matrix[index] = error_ours
        error_finite_difference = np.abs(derivative_oracle-derivative_finite_difference)
        error_matrix_finite[index] = error_finite_difference
        index += 1

    dpi = 300
    plt.figure(dpi=dpi,figsize=(10,7.2))

    for i in range(sample_number):
        if i==1:
            plt.plot(np.log(sample_interval_list), np.log(error_matrix[:, i]), label="{0}st order derivative".format(i),
                     marker='*')
        elif i==2:
            plt.plot(np.log(sample_interval_list), np.log(error_matrix[:, i]), label="{0}nd order derivative".format(i),
                     marker='*')
        elif i==3:
            plt.plot(np.log(sample_interval_list), np.log(error_matrix[:, i]), label="{0}rd order derivative".format(i),
                     marker='*')
        elif i==0:
            plt.plot(np.log(sample_interval_list), np.log(error_matrix[:, i]), label="{0}th order derivative".format(i),
                     marker='d')
        else:
            plt.plot(np.log(sample_interval_list), np.log(error_matrix[:, i]), label="{0}th order derivative".format(i),
                     marker='*')

    plt.legend()
    plt.xlabel("Log h")
    plt.ylabel("Log error")
    plt.gcf().subplots_adjust(left=0.10, top=0.90, bottom=0.18)
    plt.title("0-10th derivative errors for (sinx)sin(10x)[our method]")
    plt.show()

    dpi = 300
    plt.figure(dpi=dpi)
    for i in range(sample_number):
        if i==0:
            plt.plot(np.log(sample_interval_list),np.log(error_matrix_finite[:,i]),label="{0}th order derivative".format(i),marker='+')
        elif i==1:
            plt.plot(np.log(sample_interval_list),np.log(error_matrix_finite[:,i]),label="{0}st order derivative".format(i),marker='o')
        elif i==2:
            plt.plot(np.log(sample_interval_list),np.log(error_matrix_finite[:,i]),label="{0}nd order derivative".format(i),marker='o')
        elif i==3:
            plt.plot(np.log(sample_interval_list),np.log(error_matrix_finite[:,i]),label="{0}rd order derivative".format(i),marker='o')
        else:
            plt.plot(np.log(sample_interval_list),np.log(error_matrix_finite[:,i]),label="{0}th order derivative".format(i),marker='o')


    plt.legend()
    plt.xlabel("Log h")
    plt.ylabel("Log error")
    plt.gcf().subplots_adjust(left=0.10, top=0.90, bottom=0.18)
    plt.title("0-10th derivative errors for (sinx)sin(10x)[finite difference]")
    plt.show()

