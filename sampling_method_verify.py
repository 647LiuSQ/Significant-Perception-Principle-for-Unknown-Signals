from our_methods_vs_finite_difference import generate_vandermonde_matrxi,fitting_function,calculate_an_coefficient_through_sample_points,generate_sample_point
import numpy as np
# sample_number = 4+1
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
L=105
det_vandermonde=np.zeros(L)
i=0
for sample_number in range(5,5+L,2):

    sample_range =1
    sample_points = generate_sample_point(sample_number,sample_range)
    vandermonde = generate_vandermonde_matrxi(sample_points)
    # det_vandermonde[i] = np.linalg.det(vandermonde)
    i+=1
    function_value = np.exp(sample_points)

    # an=calculate_an_coefficient_through_sample_points(sample_points,function_value)
    an_1=calculating_the_vandermonde_inverse_through_sample_points(sample_points, function_value)

    # print(np.abs(an-an_1))
    consider_point = np.array([sample_points[sample_number//2]+sample_range/(sample_number-1)/2])
    # print(consider_point)
    #
    error = np.abs(fitting_function(consider_point,an_1)-np.exp(consider_point))/np.exp(consider_point)


    print("sample_number",sample_number,"error",error)#,det_vandermonde[i-1],np.linalg.cond(vandermonde))

