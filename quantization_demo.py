import torch 

wagi = torch.tensor([0.5, -0.31, 0.02, -1.0, 10])

skala = wagi.abs().max() / 127

calkowite = torch.round(wagi / skala).to(torch.int8)

z_powrotem = calkowite.to(torch.float32) * skala

print(calkowite, z_powrotem , (wagi - z_powrotem).abs().max())