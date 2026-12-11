
import torch
from types import SimpleNamespace
from utils import get_model

args = SimpleNamespace(
    dataset='uci',
    model='cnn'
)

domains = ['0', '1', '2', '3', '4']

for domain in domains:
    print(f'\nTesting UCI Domain {domain}')

    model = get_model(args)

    path = f'ckpt/uci/cnn/{domain}/uci_{domain}_checkpoint.pth'

    checkpoint = torch.load(path, map_location='cpu')

    try:
        result = model.load_state_dict(
            checkpoint['model_state_dict'],
            strict=True
        )

        print('Weight loading successful!')
        print(result)

    except Exception as e:
        print('Weight loading FAILED!')
        print(type(e).__name__, e)
        break

print('\nModel verification finished.')
