import torch
# Po co zeruje się gradient? backward() dodaje nowy gradient do starego w x.grad,
# zamiast go zastąpić. Bez zerowania model uczy się źle, a błędu nie widać.
x = torch.tensor(2.0, device="mps", requires_grad=True)

# 1. policz f = x² + 3x
f = x**2 + 3 *x
# 2. wywołaj backward() na f
f.backward()
# 3. wypisz x.grad i porównaj z wynikiem z kartki
print(x.grad)
# 4. policz f od nowa, wywołaj backward() drugi raz, znowu wypisz x.grad
f = x**2 + 3 *x
f.backward()
print(x.grad)

# 5. wyzeruj gradient i policz jeszcze raz
x.grad = None
f = x**2 + 3 *x
f.backward()
print(x.grad)