"""GPU detection check for PaddlePaddle and PyTorch."""
import sys


def check_paddle():
    print("=" * 40)
    print("PaddlePaddle GPU check")
    print("=" * 40)
    try:
        import paddle
        print(f"  version     : {paddle.__version__}")
        print(f"  GPU available: {paddle.is_compiled_with_cuda()}")
        if paddle.is_compiled_with_cuda():
            n = paddle.device.cuda.device_count()
            print(f"  device count : {n}")
            for i in range(n):
                props = paddle.device.cuda.get_device_properties(i)
                print(f"  device[{i}]   : {props.name}  (CUDA cap {props.major}.{props.minor})")
        else:
            print("  (no CUDA support compiled in)")
    except Exception as e:
        print(f"  ERROR: {e}")


def check_torch():
    print()
    print("=" * 40)
    print("PyTorch GPU check")
    print("=" * 40)
    try:
        import torch
        print(f"  version     : {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            print(f"  device count : {n}")
            for i in range(n):
                print(f"  device[{i}]   : {torch.cuda.get_device_name(i)}")
            print(f"  CUDA version : {torch.version.cuda}")
        else:
            print("  (no CUDA support)")
    except Exception as e:
        print(f"  ERROR: {e}")


if __name__ == "__main__":
    check_paddle()
    check_torch()
