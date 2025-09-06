import numpy as np
import math
import matplotlib.pyplot as plt
import itertools
import matplotlib
from our_methods_vs_finite_difference import generate_sample_point,generate_vandermonde_matrxi,generate_inverse_vandermonde_matrix,calculate_derivative,calculate_derivative_from_an,calculate_an_coefficient,calculate_an_coefficient_through_sample_points,calculate_derivative_through_sample_points,finite_difference,calculating_the_vandermonde_inverse_through_sample_points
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
# def sample_function(x):
#     return np.sin(x)*np.sin(10*x)

# def sample_function(x):
#     a = 2
#     return np.sin(a*x)

def sample_function(x):
    a = 2
    return np.exp(a*x)

# def function_derivative(sample_number):
#     a = 1
#
#     derivative = np.zeros(sample_number)
#     for i in range(sample_number):
#         derivative[i] =np.sin(i*np.pi/2)
#     return derivative
# def function_derivative(sample_number):
#     a = 9
#     b= 11
#     derivative = np.zeros(sample_number)
#     for i in range(sample_number):
#         derivative[i] =( a**i*np.cos(i*np.pi/2) - b**i*np.cos(i*np.pi/2))/2
#     return derivative
# def function_derivative(sample_number):
#     a = 2
#     derivative = np.zeros(sample_number)
#     for i in range(sample_number):
#         derivative[i] = a**i*np.sin(i*np.pi/2)
#     return derivative
#
def function_derivative(sample_number):
    a = 2
    derivative = np.zeros(sample_number)
    for i in range(sample_number):
        derivative[i] = a**i
    return derivative
#sample nubmer should be odd



if __name__ == '__main__':


    K_list =np.array([1,2,3,4,5,6,7,8,9,10])
    sample_interval = 0.125
    index = 0
    sample_interval_list = [0.125]#,0.00178,0.00089,0.00044,0.00022]
    # sample_interval_list = [0.0178,0.00178,0.00089,0.00044,0.00022]
    sample_number = 2 * 10 + 1

    error_matrix = np.zeros((len(K_list), sample_number))
    error_matrix_finite = np.zeros((len(K_list), sample_number))
    for K in K_list:
        sample_range = K*sample_interval
        sample_number = 2 * K + 1
        sample_points=generate_sample_point(sample_number, sample_range*2)
        function_value = sample_function(sample_points).reshape(-1,1)
        vandermonde=generate_vandermonde_matrxi(sample_points)
        inverse_vandermonde_matrix = np.linalg.inv(vandermonde)

        # an = calculate_an_coefficient(vandermonde, function_value)
        an = calculating_the_vandermonde_inverse_through_sample_points(sample_points,function_value).reshape(-1)


        derivative_ours = calculate_derivative(vandermonde,function_value)
        # derivative_ours = calculate_derivative_from_an(an)
        # print(derivative_ours)
        derivative_oracle = function_derivative(sample_number)
        # print(derivative_oracle)
        derivative_finite_difference = np.array([finite_difference(sample_interval,sample_function,sample_order) for sample_order in range(sample_number)])
        # print(derivative_finite_difference)
        error_ours = np.abs(derivative_oracle-derivative_ours)
        error_matrix[index,:sample_number] = error_ours

        # print("error_ours",error_ours)
        error_finite_difference = np.abs(derivative_oracle-derivative_finite_difference)
        # print("error_finite_difference",error_finite_difference)
        error_matrix_finite[index,:sample_number] = error_finite_difference
        index += 1
    dpi=300
    plt.figure(dpi=300)
    for i in range(sample_number):
        if i==1:
            plt.plot(2 * K_list + 1, np.log(error_matrix[:, i]), label="{0}st order derivative".format(i), marker='*')
        elif i==2:
            plt.plot(2 * K_list + 1, np.log(error_matrix[:, i]), label="{0}nd order derivative".format(i), marker='*')
        elif i==3:
            plt.plot(2 * K_list + 1, np.log(error_matrix[:, i]), label="{0}rd order derivative".format(i), marker='*')
        else:
            if i>=11:
                plt.plot(2 * K_list + 1, np.log(error_matrix[:, i]), label="{0}th order derivative".format(i), marker='o')
            elif i==10:
                plt.plot(2 * K_list + 1, np.log(error_matrix[:, i]), label="{0}th order derivative".format(i), marker='d')
            else:
                plt.plot(2 * K_list + 1, np.log(error_matrix[:, i]), label="{0}th order derivative".format(i), marker='*')


    plt.legend()
    plt.xlabel("Number of sample points")
    plt.xticks((2*K_list+1).astype(int))
    plt.ylabel("Log error")
    plt.gcf().subplots_adjust(left=0.10, top=0.90, bottom=0.18)
    plt.title("Derivative errors for e^(2x)[our method] across different number of sample points")
    # plt.savefig("Derivative errors for e^(2x)[our method] across different number of sample points.pdf",format="pdf",transparent=True,dpi=dpi)
    plt.show()
    for i in range(sample_number):
        plt.plot(2*K_list+1,np.log(error_matrix_finite[:,i]),label="{0}th order derivative".format(i),marker='o')

    plt.legend()
    plt.xlabel("log h")
    plt.ylabel("log error")
    plt.title("0-10th derivative errors for sin(x)sin(10x)[finite difference]")
    plt.show()
