import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

row = Tensor([2, 2, 1, 3]).float().reshape(1, 1, 1, 4)
five = Tensor([1, 2, 3, 4, 5]).float().reshape(1, 1, 1, 5)
sheet = Tensor([[1, 9, 2, 4], [7, 1, 8, 3], [4, 2, 3, 5]]).float().reshape(1, 1, 3, 4)
keep = Tensor([1, 2, 3, 4]).float().reshape(1, 1, 1, 4)

show("原池", keep.max_pool2d(kernel_size=(1, 2), stride=(1, 2)))
attempt("平段", lambda: row.adaptive_max_pool2d((1, 2)))
attempt("五段", lambda: five.adaptive_max_pool2d((1, 2)))
attempt("格子", lambda: sheet.adaptive_max_pool2d((2, 2)))
attempt("层格", lambda: nn.AdaptiveMaxPool2d((2, 2))(sheet))

def graded():
    src = Tensor([2, 2, 1, 3]).float().reshape(1, 1, 1, 4)
    out = src.adaptive_max_pool2d((1, 2))
    out.reshape(-1)[0].backward()
    return src.grad

try:
    show("梯度", graded())
except Exception as exc:
    traceback.print_exc()
    print("梯度", type(exc).__name__, exc)

def graded_sheet():
    src = Tensor([[1, 9, 2, 4], [7, 1, 8, 3], [4, 2, 3, 5]]).float().reshape(1, 1, 3, 4)
    out = src.adaptive_max_pool2d((2, 2))
    out.reshape(-1)[0].backward()
    return src.grad

try:
    show("格梯度", graded_sheet())
except Exception as exc:
    print("格梯度", type(exc).__name__, exc)
