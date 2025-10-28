import sys
import numpy as np
import glob
import os

class _PrintColorPrefix:
    BLUE = "\033[1;34m"
    YELLOW = "\033[0;33m"
    RESET = "\033[0;0m"

class ColorPrint:
    @staticmethod
    def print_yellow(text):
        print(">> %s%s%s" % (_PrintColorPrefix.YELLOW, text, _PrintColorPrefix.RESET))
    
    @staticmethod
    def print_blue(text):
        print(">> %s%s%s" % (_PrintColorPrefix.BLUE, text, _PrintColorPrefix.RESET))


curr_dir = os.path.dirname(os.path.realpath(__file__))


def compare_data(golden_file, output_file, d_type):
    d_type_dict = {
        "int64": np.int64,
        "int32": np.int32,
        "float32": np.float32,
        "float16": np.float16,
    }
    dtype = d_type_dict.get(d_type)

    output_golden = np.fromfile(golden_file, dtype)
    output_actual = np.fromfile(output_file, dtype)
    print(output_golden)
    print(output_actual)

    diff_lst = [True if x == 0 else False for x in np.abs(np.subtract(output_actual, output_golden))]
    if all(diff_lst):
        ColorPrint.print_blue("PASS")
    else:
        ColorPrint.print_yellow("FAIL")
    

def process(golden_file_name, actual_file_name, d_type):
    golden_file = os.path.join(curr_dir, golden_file_name)
    output_file = os.path.join(curr_dir, actual_file_name)
    result = compare_data(golden_file, output_file, d_type)

if __name__ == '__main__':
    process(sys.argv[1], sys.argv[2], sys.argv[3])