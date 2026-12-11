import os, platform, time
import torch


def get_device(prefer_cuda=True):
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def file_size_mb(path):
    return os.path.getsize(path) / 2 ** 20


def hardware_info():
    d = {"platform": platform.platform(), "processor": platform.processor() or "n/a", "logical CPUs": os.cpu_count(),
         "torch": torch.__version__, "torch CPU threads": torch.get_num_threads(),
         "CUDA available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        d["GPU"] = torch.cuda.get_device_name(0)
    return d


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter(); return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t0) * 1000
