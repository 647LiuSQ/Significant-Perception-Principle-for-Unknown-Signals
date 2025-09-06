import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
from our_methods_vs_finite_difference import sample_function,calculating_the_vandermonde_inverse_through_sample_points,fitting_function,calculate_an_coefficient_through_sample_points
import copy
from scipy.interpolate import CubicSpline
number_sample_points = 16
def generate_sample_point_odd(sample_number,sample_interval):
    sample_points = np.array([i for i in range(sample_number)])-sample_number//2
    sample_points = sample_points*sample_interval
    # print(sample_points)
    return sample_points
def generate_sample_points(number_sample_points,sample_interval):
    assert number_sample_points%2 ==0
    sample_points = np.zeros(number_sample_points)
    for i in range(number_sample_points//2):
        sample_points[i] = -(-i+number_sample_points//2-1+0.5) *sample_interval
        sample_points[number_sample_points-i-1] = (-i+number_sample_points//2-1+0.5) *sample_interval
    return sample_points

def mean_2(function_values):
    length = len(function_values)
    mean_2_function_values = np.zeros(length//2)
    for i in range(length//2):
        mean_2_function_values[i] = (function_values[2*i]+function_values[2*i+1])/2
    return mean_2_function_values

def upsample_2(function_values):
    length = len(function_values)
    upsample_2_function_values = np.zeros(length*2)
    for i in range(length):
        upsample_2_function_values[2*i] = function_values[i]
        upsample_2_function_values[2*i+1] = function_values[i]
    return upsample_2_function_values

def add_coefficient(a1,a2):
    a = copy.copy(a1)
    for i in range(len(a2)):
        a[i] =a[i]+a2[i]
    return a


def conv1d_edge_padding(signal, kernel, stride=1, padding=0):
    """
    一维卷积操作（使用端点值填充）

    参数:
    signal -- 输入信号 (一维数组)
    kernel -- 卷积核 (一维数组)
    stride -- 卷积步长 (默认为1)
    padding -- 在信号两侧填充的数量 (默认为0)

    返回:
    result -- 卷积结果 (一维数组)
    """
    # 使用端点值填充信号
    if padding > 0:

        # 左侧填充：重复第一个元素padding次
        left_pad = [signal[0]] * padding
        # 右侧填充：重复最后一个元素padding次
        right_pad = [signal[-1]] * padding
        padded_signal = left_pad + list(signal) + right_pad

    else:
        padded_signal = signal

    # 获取信号和卷积核的长度
    signal_len = len(padded_signal)

    kernel_len = len(kernel)

    # 计算输出长度
    output_len = (signal_len - kernel_len) // stride + 1

    # 初始化结果列表
    result = []

    # 执行卷积操作
    for i in range(0, output_len * stride, stride):
        # 计算当前窗口的起始和结束位置
        start = i
        end = i + kernel_len

        # 提取当前窗口的信号段
        window = padded_signal[start:end]

        # 计算点积 (信号段与卷积核)
        dot_product = sum([w * k for w, k in zip(window, kernel)])
        result.append(dot_product)

    return result


def extract_value(sample_number,function_values):
    length = len(function_values)
    sample_list = list((np.array(range(sample_number))-sample_number//2) +length//2)
    print(sample_list)
    print(length)
    return function_values[sample_list]


def generate_sample_point_from_start(sample_start,sample_inverval,total_sample_points):
    sample_points = np.array([sample_start + i*sample_inverval for i in range(total_sample_points)])
    return sample_points


def generate_sub_sample_points_area_and_corresponding_function_values(sample_points,function_values,middle_sample_points,level_of_pyramid,sub_sample_points_number):
    half_length = level_of_pyramid*(sub_sample_points_number//2)*4
    new_interest_area_value = []
    new_interest_area = []
    length_of_sample_points = len(sample_points)
    print("middle_sample_points-half_length<0",middle_sample_points-half_length<0)
    print("middle_sample_points+half_length+1>length_of_sample_points",middle_sample_points+half_length+1>length_of_sample_points)
    if middle_sample_points-half_length<0:
       new_interest_area_value= [function_values[0]] *(half_length-middle_sample_points) +new_interest_area
       temp_list=[sample_points[0]-(sample_points[1]-sample_points[0])* (i+1) for i in range(half_length-middle_sample_points)]
       temp_list.reverse()
       new_interest_area =temp_list +new_interest_area
       print("new interest area 1", new_interest_area)
    new_interest_area_value += list(function_values[max(middle_sample_points-half_length,0):min(middle_sample_points+1+half_length,length_of_sample_points)])
    new_interest_area += list(sample_points[max(middle_sample_points-half_length,0):min(middle_sample_points+1+half_length,length_of_sample_points)])
    print("new interest area 2", new_interest_area)
    if middle_sample_points+half_length+1>length_of_sample_points:
        new_interest_area_value = new_interest_area_value+[function_values[length_of_sample_points-1]] * (half_length + middle_sample_points-length_of_sample_points+1)
        new_interest_area = new_interest_area +[sample_points[length_of_sample_points-1]+(sample_points[1]-sample_points[0])* (i+1) for i in range(half_length + middle_sample_points-length_of_sample_points+1)]
        print("new interest area 3", new_interest_area)
    print("new_interest_area",len(new_interest_area))
    print("new_interest_area_value",len(new_interest_area_value))
    print(new_interest_area)
    print(sample_points[middle_sample_points])
    print(new_interest_area_value)
    return new_interest_area_value,new_interest_area


def whole_fitting(sample_function,total_sample_points,sample_inverval,sample_start,level_of_pyramid,sub_sample_points_number,resample_number=4,title='(sinx)sin(10x)'):
    sample_points = generate_sample_point_from_start(sample_start,sample_inverval,total_sample_points)
    function_values = sample_function(sample_points)
    plot_points = []
    value = []
    value_origin = []
    value_cs = []
    value_linear = []
    for i in range(total_sample_points):
        function_values_sub_area,sample_points_sub_area=generate_sub_sample_points_area_and_corresponding_function_values(sample_points,function_values,i,level_of_pyramid,sub_sample_points_number)
        print("sample_points_sub_area",sample_points_sub_area)
        cs = CubicSpline(np.array(sample_points_sub_area), np.array(function_values_sub_area), bc_type='natural')
        an_i = pyramid_new_difference(function_values_sub_area,sample_points_sub_area,level_of_pyramid,sub_sample_points_number)
        # an_i = pyramid_new(function_values_sub_area,sample_points_sub_area,level_of_pyramid,sub_sample_points_number)

        an_origin_i=origin_new(function_values_sub_area,sample_points_sub_area,sub_sample_points_number)
        if i==0:
            plot_points_i = np.linspace(sample_points[0], sample_points[0]+sample_inverval/2, resample_number//2, endpoint=False)
            value_i=fitting_function(plot_points_i-sample_points[0], an_i)
            value_origin_i =  fitting_function(plot_points_i-sample_points[0], an_origin_i)
            value_cs_i = cs(plot_points_i)
            value_linear_i  = np.array([linear_interpolation(np.array(sample_points_sub_area), np.array(function_values_sub_area), x) for x in plot_points_i])
        elif i==total_sample_points-1:
            plot_points_i = np.linspace(sample_points[i]-sample_inverval / 2, sample_points[i], resample_number//2+1)
            value_i = fitting_function(plot_points_i-sample_points[i], an_i)
            value_origin_i =  fitting_function(plot_points_i-sample_points[i], an_origin_i)
            value_cs_i = cs(plot_points_i)
            value_linear_i  = np.array([linear_interpolation(np.array(sample_points_sub_area), np.array(function_values_sub_area), x) for x in plot_points_i])
        else:
            plot_points_i = np.linspace(sample_points[i] - sample_inverval / 2, sample_points[i]+sample_inverval / 2, resample_number, endpoint=False)
            value_i = fitting_function(plot_points_i-sample_points[i], an_i)
            value_origin_i =  fitting_function(plot_points_i-sample_points[i], an_origin_i)
            value_cs_i = cs(plot_points_i)
            value_linear_i  = np.array([linear_interpolation(np.array(sample_points_sub_area), np.array(function_values_sub_area), x) for x in plot_points_i])

        plot_points += list(plot_points_i)
        value += list(value_i)
        value_origin +=list(value_origin_i)
        value_cs +=list(value_cs_i)
        value_linear += list(value_linear_i)
    plot_points=np.array(plot_points)
    value = np.array(value)
    value_origin = np.array(value_origin)
    value_cs= np.array(value_cs)
    value_linear = np.array(value_linear)
    dpi=300
    sample_value = sample_function(plot_points)
    plt.figure(dpi=dpi)
    plt.plot(plot_points,sample_value,label="Interpolation points",marker="*",markersize=0.5,linestyle='')
    plt.xlabel("Interpolation points")
    plt.ylabel("Oracle vaule")
    plt.title(f"{title} function value")
    plt.gcf().subplots_adjust(left=0.10, top=0.90, bottom=0.18)
    plt.legend()
    # plt.savefig(f"{title} function value.pdf", format="pdf", transparent=True,dpi=dpi)
    plt.show()
    dpi=300
    plt.figure(dpi=dpi)

    plt.plot(plot_points, np.log(np.abs(value_cs-sample_value)),linewidth=0.1, label="cubic", marker="+",markersize=0.5,linestyle='')
    plt.plot(plot_points, np.log(np.abs(value_linear-sample_value)),linewidth=0.1, label="linear", marker="x",markersize=0.5,linestyle='')
    plt.plot(plot_points, np.log(np.abs(value_origin-sample_value)),linewidth=0.1, label="ours method", marker="d",markersize=0.5,linestyle='')
    #plt.plot(plot_points, sample_function(plot_points), label="orgin", marker="*")
    print("error value pyramid",np.mean((sample_function(plot_points)-value)**2))
    print("error value origin",np.mean((sample_function(plot_points)-value_origin)**2))
    print("error value cubic",np.mean((sample_function(plot_points)-value_cs)**2))
    print("error value linear", np.mean((sample_function(plot_points) - value_linear) ** 2))
    print("error abs value pyramid",np.sum(np.abs((sample_function(plot_points)-value))))
    print("error abs value origin",np.sum(np.abs((sample_function(plot_points)-value_origin))))
    print("error abs value cubic",np.sum(np.abs((sample_function(plot_points)-value_cs))))
    print("error abs value linear",np.sum(np.abs((sample_function(plot_points)-value_linear))))
    print("error abs value pyramid remove boundary",np.sum(np.abs((sample_function(plot_points)-value)[3*sub_sample_points_number:-3*sub_sample_points_number])))
    print("error abs value origin remove boundary",np.sum(np.abs((sample_function(plot_points)-value_origin)[3*sub_sample_points_number:-3*sub_sample_points_number])))
    print("error abs value cubic remove boundary",np.sum(np.abs((sample_function(plot_points)-value_cs)[3*sub_sample_points_number:-3*sub_sample_points_number])))
    print("error abs value linear remove boundary",np.sum(np.abs((sample_function(plot_points)-value_linear)[3*sub_sample_points_number:-3*sub_sample_points_number])))
    plt.plot(plot_points, np.log(np.abs(value-sample_value)),linewidth=0.1, label="multi-resolution encoding", marker="o",markersize=0.5,linestyle='')
    plt.legend()
    plt.xlabel("Interpolation points")
    plt.ylabel("Log absolute error")
    plt.title(f"{title} representation error")
    plt.gcf().subplots_adjust(left=0.10, top=0.90, bottom=0.18)
    # plt.savefig(f"{title} representation error.pdf", format="pdf", transparent=True,dpi=dpi)
    plt.show()

    dpi = 300
    plt.figure(dpi=dpi)

    plt.plot(plot_points[3*sub_sample_points_number:-3*sub_sample_points_number], np.log(np.abs(value_cs - sample_value)[3*sub_sample_points_number:-3*sub_sample_points_number]), linewidth=0.1, label="cubic", marker="+",
             markersize=0.5, linestyle='')
    plt.plot(plot_points[3*sub_sample_points_number:-3*sub_sample_points_number], np.log(np.abs(value_linear - sample_value)[3*sub_sample_points_number:-3*sub_sample_points_number]), linewidth=0.1, label="linear", marker="x",
             markersize=0.5, linestyle='')
    plt.plot(plot_points[3*sub_sample_points_number:-3*sub_sample_points_number], np.log(np.abs(value_origin - sample_value)[3*sub_sample_points_number:-3*sub_sample_points_number]), linewidth=0.1, label="ours method", marker="d",
             markersize=0.5, linestyle='')
    # plt.plot(plot_points, sample_function(plot_points), label="orgin", marker="*")

    plt.plot(plot_points[3*sub_sample_points_number:-3*sub_sample_points_number], np.log(np.abs(value - sample_value)[3*sub_sample_points_number:-3*sub_sample_points_number]), linewidth=0.1, label="multi-resolution encoding",
             marker="o", markersize=0.5, linestyle='')
    plt.legend()
    plt.xlabel("Interpolation points")
    plt.ylabel("Log absolute error")
    plt.title(f"{title} representation error remove boundary")
    plt.gcf().subplots_adjust(left=0.10, top=0.90, bottom=0.18)
    # plt.savefig(f"{title} representation error remove boundary.pdf", format="pdf", transparent=True, dpi=dpi)

    plt.show()

def origin_new(function_values_sub_area,sample_points_sub_area,sub_sample_points=3):
    sample_interval = sample_points_sub_area[1] - sample_points_sub_area[0]
    number_sample_points = len(sample_points_sub_area)
    sample_points = generate_sample_point_odd(number_sample_points, sample_interval)
    calculate_1=extract_value(sub_sample_points,np.array(function_values_sub_area))
    calculate_sample1=extract_value(sub_sample_points,sample_points)
    # return calculating_the_vandermonde_inverse_through_sample_points(calculate_sample1, calculate_1)
    return calculate_an_coefficient_through_sample_points(calculate_sample1, calculate_1)



import numpy as np

def linear_upsample_2x(signal):
    """
    对一维信号进行线性上采样 2 倍。

    参数:
    signal (numpy.ndarray): 输入的一维信号。

    返回:
    numpy.ndarray: 上采样后的信号。
    """
    if not isinstance(signal, np.ndarray) or signal.ndim != 1:
        raise ValueError("输入必须是一个一维的 NumPy 数组。")

    original_length = len(signal)
    # 新信号的长度将是 2 * original_length - 1
    # 例如，如果原始信号有 N 个点，那么新信号将有 N 个原始点和 N-1 个插值点
    upsampled_length = 2 * original_length - 1
    upsampled_signal = np.zeros(upsampled_length)

    # 放置原始信号点
    upsampled_signal[::2] = signal

    # 插入新点（线性插值）
    for i in range(0, upsampled_length - 1, 2):
        if i + 1 < upsampled_length:  # 确保不会越界
            upsampled_signal[i + 1] = (upsampled_signal[i] + upsampled_signal[i + 2]) / 2

    return upsampled_signal

def linear_interpolation(x_known, y_known, x_new):
    """
    对一维信号进行线性插值。

    Args:
        x_known (np.array): 已知数据点的X坐标数组（必须是升序）。
        y_known (np.array): 已知数据点的Y坐标数组。
        x_new (float or np.array): 需要插值的新的X坐标。

    Returns:
        float or np.array: 对应x_new的插值Y值。
    """
    # 确保x_known是升序的，并且找到x_new所在的区间
    # np.searchsorted 查找 x_new 在 x_known 中应该插入的位置，以保持排序
    # side='right' 确保在精确匹配时，返回的是右侧索引，即 x_known[i] < x_new <= x_known[i+1]
    idx = np.searchsorted(x_known, x_new, side='right') - 1

    # 处理边界情况：如果x_new小于最小的x_known或大于最大的x_known，
    # 我们可以选择外推，或者在这里返回NaN/进行限制。
    # 这里我们简单地将其限制在已知数据的范围内。
    idx = np.clip(idx, 0, len(x_known) - 2) # 确保索引在有效范围内，至少有x_known[i]和x_known[i+1]

    x0 = x_known[idx]
    y0 = y_known[idx]
    x1 = x_known[idx + 1]
    y1 = y_known[idx + 1]

    # 避免除以零的情况，如果 x0 == x1（尽管在通常有序数据中不会发生）
    # 或者如果x_new恰好在x0处
    if x1 - x0 == 0:
        return y0
    else:
        # 线性插值公式
        return y0 + (y1 - y0) * ((x_new - x0) / (x1 - x0))

def pyramid_new_difference(function_values_sub_area,sample_points_sub_area,level_of_pyramid=2,sub_sample_points=3):
    kernel = np.ones(3) / 3.0
    # kernel = np.array([0.1, 0.9, 0.1]) / (0.1 + 0.9 + 0.1)
    if level_of_pyramid==2:
        sample_interval = sample_points_sub_area[1]- sample_points_sub_area[0]
        number_sample_points = len(sample_points_sub_area)

        Gaussian_L2 = conv1d_edge_padding(function_values_sub_area, kernel, 2, padding=1)
        sample_points = generate_sample_point_odd(number_sample_points, sample_interval * 2)
        sample_points_2 = generate_sample_point_odd(number_sample_points//2+1, sample_interval * 2)

        L1 = np.array(np.array(function_values_sub_area) - linear_upsample_2x(np.array(Gaussian_L2)))
        L2 = np.array(Gaussian_L2)#np.array(conv1d_edge_padding(Gaussian_L2, np.ones(3) / 3.0, 2, padding=1))
        print(len(L2))
        print(len(L1))
        calculate_1=extract_value(sub_sample_points,L1)
        calculate_2=extract_value(sub_sample_points,L2)

        calculate_sample1=extract_value(sub_sample_points,sample_points)
        calculate_sample2=extract_value(sub_sample_points,sample_points_2)


        an_2 = calculate_an_coefficient_through_sample_points(calculate_sample2, calculate_2)
        an_1 = calculate_an_coefficient_through_sample_points(calculate_sample1, calculate_1)

        an_combined = add_coefficient(an_1, an_2)
    if level_of_pyramid==3:
        sample_interval = sample_points_sub_area[1] - sample_points_sub_area[0]
        number_sample_points = len(sample_points_sub_area)

        Gaussian_L2 = conv1d_edge_padding(function_values_sub_area, kernel, 2, padding=1)
        Gaussian_L3 = conv1d_edge_padding(Gaussian_L2, kernel, 2, padding=1)

        sample_points = generate_sample_point_odd(number_sample_points, sample_interval * 2)
        sample_points_2 = generate_sample_point_odd(number_sample_points // 2 + 1, sample_interval * 2)
        sample_points_3 = generate_sample_point_odd((number_sample_points // 2 + 1)//2+1, sample_interval * 4)

        L1 = np.array(np.array(function_values_sub_area) - linear_upsample_2x(np.array(Gaussian_L2)))
        # down_Gaussian_L2 = np.array(conv1d_edge_padding(Gaussian_L2, np.ones(3) / 3.0, 2, padding=1))
        # down_Gaussian_L3 = np.array(conv1d_edge_padding(Gaussian_L3, np.ones(3) / 3.0, 2, padding=1))
        L2 = np.array(Gaussian_L2)-linear_upsample_2x(np.array(Gaussian_L3))
        L3 = np.array(Gaussian_L3)

        # print(len(L2))
        # print(len(L1))
        calculate_1 = extract_value(sub_sample_points, L1)
        calculate_2 = extract_value(sub_sample_points, L2)
        calculate_3 = extract_value(sub_sample_points, L3)

        calculate_sample1 = extract_value(sub_sample_points, sample_points)
        calculate_sample2 = extract_value(sub_sample_points, sample_points_2)
        calculate_sample3 = extract_value(sub_sample_points, sample_points_3)

        an_3 = calculate_an_coefficient_through_sample_points(calculate_sample3, calculate_3)
        an_2 = calculate_an_coefficient_through_sample_points(calculate_sample2, calculate_2)
        an_1 = calculate_an_coefficient_through_sample_points(calculate_sample1, calculate_1)

        an_combined = add_coefficient(an_1, an_2)
        an_combined = add_coefficient(an_combined, an_3)

    return an_combined


def pyramid_new(function_values_sub_area,sample_points_sub_area,level_of_pyramid=2,sub_sample_points=3):
    if level_of_pyramid==2:
        sample_interval = sample_points_sub_area[1]- sample_points_sub_area[0]
        number_sample_points = len(sample_points_sub_area)
        Gaussian_L2 = conv1d_edge_padding(function_values_sub_area, np.ones(3) / 3.0, 1, padding=1)
        sample_points = generate_sample_point_odd(number_sample_points, sample_interval * 2)
        sample_points_2 = generate_sample_point_odd(number_sample_points//2+1, sample_interval * 2)

        L1 = np.array(np.array(function_values_sub_area) - np.array(Gaussian_L2))
        L2 = np.array(conv1d_edge_padding(Gaussian_L2, np.ones(3) / 3.0, 2, padding=1))
        print(len(L2))
        print(len(L1))
        calculate_1=extract_value(sub_sample_points,L1)
        calculate_2=extract_value(sub_sample_points,L2)

        calculate_sample1=extract_value(sub_sample_points,sample_points)
        calculate_sample2=extract_value(sub_sample_points,sample_points_2)


        an_2 = calculate_an_coefficient_through_sample_points(calculate_sample2, calculate_2)
        an_1 = calculate_an_coefficient_through_sample_points(calculate_sample1, calculate_1)

        an_combined = add_coefficient(an_1, an_2)
    if level_of_pyramid==3:
        sample_interval = sample_points_sub_area[1] - sample_points_sub_area[0]
        number_sample_points = len(sample_points_sub_area)
        Gaussian_L2 = conv1d_edge_padding(function_values_sub_area, np.ones(3) / 3.0, 1, padding=1)
        Gaussian_L3 = conv1d_edge_padding(function_values_sub_area, np.ones(5) / 5.0, 1, padding=2)

        sample_points = generate_sample_point_odd(number_sample_points, sample_interval * 2)
        sample_points_2 = generate_sample_point_odd(number_sample_points // 2 + 1, sample_interval * 2)
        sample_points_3 = generate_sample_point_odd((number_sample_points // 2 + 1)//2+1, sample_interval * 4)

        L1 = np.array(np.array(function_values_sub_area) - np.array(Gaussian_L2))
        down_Gaussian_L2 = np.array(conv1d_edge_padding(Gaussian_L2, np.ones(3) / 3.0, 2, padding=1))
        down_Gaussian_L3 = np.array(conv1d_edge_padding(Gaussian_L3, np.ones(3) / 3.0, 2, padding=1))
        L2 = down_Gaussian_L2-down_Gaussian_L3
        L3 = np.array(conv1d_edge_padding(down_Gaussian_L3, np.ones(3) / 3.0, 2, padding=1))

        print(len(L2))
        print(len(L1))
        calculate_1 = extract_value(sub_sample_points, L1)
        calculate_2 = extract_value(sub_sample_points, L2)
        calculate_3 = extract_value(sub_sample_points, L3)

        calculate_sample1 = extract_value(sub_sample_points, sample_points)
        calculate_sample2 = extract_value(sub_sample_points, sample_points_2)
        calculate_sample3 = extract_value(sub_sample_points, sample_points_3)

        an_3 = calculate_an_coefficient_through_sample_points(calculate_sample3, calculate_3)
        an_2 = calculate_an_coefficient_through_sample_points(calculate_sample2, calculate_2)
        an_1 = calculate_an_coefficient_through_sample_points(calculate_sample1, calculate_1)

        an_combined = add_coefficient(an_1, an_2)
        an_combined = add_coefficient(an_combined, an_3)

    return an_combined
whole_fitting(sample_function,300,0.0125,-10,2,9,4,'(sinx)sin(10x)')

# whole_fitting(sample_function,300,0.0125,-10,2,9,4,'(sinx)sin(10x)')
#whole_fitting(sample_function,300,0.03125,-10,2,5,4,'e^(2x)')


